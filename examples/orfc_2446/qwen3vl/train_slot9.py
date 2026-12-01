#!/usr/bin/env python3
"""Train ORFC SoftPQ on Qwen3-VL-8B slot-9 ImageNet features.

Uses original ORFC per-image normalization, R-D objective and ECVQ hard
assignment. Batches contain equal token counts; each image retains its own
RoPE grid. The input split is explicit and validation must be disjoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cofai.backbone.frozen_tail import Qwen3VLVisionFrozenTail
from cofai.latent_codecs.orfc_normalization import normalize_orfc_features, denormalize_orfc_features
from cofai.ops.orfc import batched_assign, batched_kmeans
from examples.orfc_2446.offline.soft_pq import FeatureCodec, OrthogonalTransform, SoftPQ, load_codec, save_codec

PROJECT = Path(os.environ.get('PROJECT_ROOT', ROOT)).expanduser()
FEATURES = Path(os.environ.get('ORFC_FEATURES_ROOT', PROJECT / 'features/train')).expanduser()
CHECKPOINTS = Path(os.environ.get('ORFC_CHECKPOINTS_ROOT', PROJECT / 'weights/orfc_2446')).expanduser()
DEFAULT_FEATURES = str(FEATURES / 'qwen3vl_8b_instruct/blk08')
DEFAULT_OUTPUT = str(CHECKPOINTS / 'qwen3vl_8b_instruct_slot9')
DEFAULT_MODEL = os.environ.get('QWEN_MODEL_PATH', 'Qwen/Qwen3-VL-8B-Instruct')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feature-dir', type=Path, default=Path(DEFAULT_FEATURES))
    p.add_argument('--output-dir', type=Path, default=Path(DEFAULT_OUTPUT))
    p.add_argument('--model-path', default=DEFAULT_MODEL)
    p.add_argument('--device', default='cuda:3')
    p.add_argument('--K', type=int, default=64)
    p.add_argument('--embedding-dim', type=int, default=32)
    p.add_argument('--embed-dim', type=int, default=1152, help='1152 for Qwen3-VL-8B; smaller values only for tests')
    p.add_argument('--lmbda', type=float, default=0.5)
    p.add_argument('--prior-floor', type=float, default=0.0)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--max-batch-tokens', type=int, default=10000)
    p.add_argument('--tau-start', type=float, default=0.5)
    p.add_argument('--tau-end', type=float, default=0.005)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--init-samples', type=int, default=32768)
    p.add_argument('--kmeans-iters', type=int, default=50)
    p.add_argument('--warm-start-npz', type=Path, help='Optional ORFC OPQ init with R, codebooks, and optional usage')
    p.add_argument('--loss', choices=['delta_l_ref', 'mse'], default='delta_l_ref')
    p.add_argument('--tail-output', choices=['blocks', 'post_norm'], default='blocks', help='blocks matches original ORFC; post_norm matches PQFCv2')
    p.add_argument('--tail-checkpoint-segments', type=int, default=3)
    p.add_argument('--teacher-cache-dir', type=Path, help='Shared precomputed teacher features; only full-width batches use cache')
    p.add_argument('--resume-perf-override', action='store_true', help='Permit safe batch/checkpoint/teacher-cache changes on resume')
    p.add_argument('--val-every', type=int, default=10)
    p.add_argument('--train-limit', type=int, default=0, help='Smoke tests only')
    p.add_argument('--val-limit', type=int, default=0, help='Smoke tests only')
    p.add_argument('--resume', action='store_true')
    return p.parse_args()


def split_and_grids(folder: Path, dim: int, train_limit=0, val_limit=0):
    def read_names(filename):
        names = [line.strip() for line in (folder / filename).read_text().splitlines() if line.strip()]
        if not names or len(names) != len(set(names)):
            raise ValueError(f'{filename} is empty or contains duplicate names')
        if any(Path(n).name != n or n.endswith('.npy') for n in names):
            raise ValueError(f'{filename} must contain bare feature basenames without .npy')
        return names
    train, val = read_names('train.txt'), read_names('val.txt')
    if set(train) & set(val):
        raise ValueError('Training and validation overlap')
    if not train_limit and not val_limit and (len(train), len(val)) != (4800, 200):
        raise ValueError(f'Expected 4800/200 split, got {len(train)}/{len(val)}')
    if train_limit:
        train = train[:train_limit]
    if val_limit:
        val = val[:val_limit]
    grid_map = json.loads((folder / 'grid_thw.json').read_text())
    grids = {}
    for name in train + val:
        if name not in grid_map:
            raise ValueError(f'Missing grid_thw for {name}')
        grid = tuple(map(int, grid_map[name]))
        if len(grid) != 3 or grid[0] != 1 or min(grid[1:]) < 1:
            raise ValueError(f'Invalid image grid {name}: {grid}')
        fpath = folder / f'{name}.npy'
        shape = np.load(fpath, mmap_mode='r', allow_pickle=False).shape
        if shape != (grid[1] * grid[2], dim):
            raise ValueError(f'{fpath}: shape {shape} does not match grid {grid} and dim {dim}')
        grids[name] = grid
    return train, val, grids


def token_batches(names, grids, batch_size, max_batch_tokens, seed):
    if batch_size < 1 or max_batch_tokens < 1:
        raise ValueError('batch-size and max-batch-tokens must be positive')
    buckets = defaultdict(list)
    for name in names:
        t, h, w = grids[name]
        buckets[t * h * w].append(name)
    rng = random.Random(seed)
    batches = []
    for length, group in sorted(buckets.items()):
        rng.shuffle(group)
        width = max(1, min(batch_size, max_batch_tokens // length))
        batches.extend(group[i:i + width] for i in range(0, len(group), width))
    rng.shuffle(batches)
    return batches


def read_batch(folder, names, device):
    arrays = [np.asarray(np.load(folder / (name + '.npy'), allow_pickle=False), dtype=np.float32) for name in names]
    return torch.from_numpy(np.stack(arrays)).to(device)


def initialize(codec, args, train, grids, device):
    if args.warm_start_npz:
        with np.load(args.warm_start_npz, allow_pickle=False) as data:
            R = np.asarray(data['R'], np.float32)
            cb = np.asarray(data['codebooks'], np.float32)
            if R.shape != (args.embed_dim, args.embed_dim) or cb.shape != (codec.pq.G, args.K, args.embedding_dim):
                raise ValueError(f'Warm-start shapes {R.shape}/{cb.shape} do not match codec')
            if 'split_sha256' in data and str(data['split_sha256']) != args.split_sha256:
                raise ValueError('OPQ initialization belongs to a different train/validation split')
            if not np.isfinite(R).all() or not np.isfinite(cb).all():
                raise ValueError('Non-finite OPQ initialization')
            codec.transform.init_from_opq(R)
            codec.pq.init_codebooks(cb)
            if 'usage' in data and codec.use_rate:
                codec.pq.init_prior_from_freq(data['usage'])
        print(f'Initialized rotation and codebooks from OPQ: {args.warm_start_npz}', flush=True)
        return
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(train))
    per_image = max(1, math.ceil(args.init_samples / len(train)))
    sample_chunks, collected = [], 0
    for idx in order:
        raw = read_batch(args.feature_dir, [train[int(idx)]], device)
        norm, _, _ = normalize_orfc_features(raw, mode='per_image')
        n = min(per_image, norm.shape[1], args.init_samples - collected)
        ids = rng.choice(norm.shape[1], n, replace=False)
        sample_chunks.append(norm[0, ids].cpu())
        collected += n
        if collected >= args.init_samples:
            break
    samples = torch.cat(sample_chunks).to(device)
    if samples.shape[0] < args.K:
        raise ValueError('Not enough initialization vectors for K')
    sub = samples.reshape(-1, codec.pq.G, args.embedding_dim).permute(1, 0, 2).contiguous()
    with torch.no_grad():
        centers = batched_kmeans(sub, args.K, max_iter=args.kmeans_iters, device=device, verbose=True)
        codec.pq.codebooks.copy_(centers)
        if codec.use_rate:
            labels = batched_assign(sub, centers, device=device)[1]
            counts = torch.zeros(codec.pq.G, args.K, device=device)
            counts.scatter_add_(1, labels, torch.ones_like(labels, dtype=counts.dtype))
            codec.pq.init_prior_from_freq(counts)
    print(f'Initialized codebooks from {collected} training tokens', flush=True)


def tail_forward(tail, x, grids, segments=0, output='blocks'):
    tail.set_grids([(int(g[1]), int(g[2])) for g in grids])
    original_shape = x.shape
    x = x.reshape(-1, x.shape[-1]).to(tail.tail_dtype)
    cu, pos = tail._cu_seqlens, tail._position_embeddings
    blocks = list(tail.blocks)
    chunk = max(1, math.ceil(len(blocks) / max(segments, 1)))
    for start in range(0, len(blocks), chunk):
        group = blocks[start:start + chunk]
        def run(hidden, group=group):
            for block in group:
                hidden = block(hidden, cu_seqlens=cu, position_embeddings=pos)
            return hidden
        x = checkpoint(run, x, use_reentrant=False) if segments and x.requires_grad else run(x)
    if output == 'post_norm':
        x = tail.norm(x)
    return x.reshape(original_shape)


def compute_batch(codec, raw, tail, grids, args, training, teacher_cached=None):
    normalized, mean, std = normalize_orfc_features(raw, mode='per_image')
    restored, _ = codec(normalized)
    if args.loss == 'mse':
        total = (normalized - restored).square().sum()
    else:
        decoded = denormalize_orfc_features(restored, mean, std, mode='per_image')
        if teacher_cached is None:
            with torch.no_grad():
                teacher = tail_forward(tail, raw, grids, output=args.tail_output)
        else:
            teacher = teacher_cached
        student = tail_forward(tail, decoded, grids, segments=args.tail_checkpoint_segments if training else 0, output=args.tail_output)
        total = (teacher.float() - student.float()).square().sum()
    tokens = raw.shape[0] * raw.shape[1]
    rate = codec._last_rate if codec.use_rate else total.new_zeros(())
    loss = total / tokens if not codec.use_rate else args.lmbda * total / tokens + rate
    return loss, total.detach(), rate.detach(), tokens


def atomic_torch_save(obj, path):
    temp = path.with_name(path.name + '.tmp')
    torch.save(obj, temp)
    os.replace(temp, path)


def temperature_for_epoch(epoch_index, epochs, tau_start, tau_end):
    """Exponential temperature at a zero-based epoch, including on resume."""
    if not tau_start:
        return 0.0
    return tau_start * (tau_end / tau_start) ** (epoch_index / max(epochs - 1, 1))


def main():
    args = parse_args()
    if args.embed_dim % args.embedding_dim or args.K < 2 or args.epochs < 1 or args.lmbda < 0:
        raise ValueError('Invalid dimensions, K, epochs or lambda')
    if args.val_every < 1 or args.tau_start < 0 or args.tau_end <= 0:
        raise ValueError('Invalid validation interval or temperature')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    train, val, grids = split_and_grids(args.feature_dir, args.embed_dim, args.train_limit, args.val_limit)
    split_digest = hashlib.sha256(('\n'.join(train) + '\n--val--\n' + '\n'.join(val)).encode()).hexdigest()
    args.split_sha256 = split_digest
    run_name = (f'blk08_K{args.K}_e{args.embedding_dim}_lmbda{args.lmbda}'
                f'_lr{args.lr}_{args.loss}_{args.tail_output}_pf{args.prior_floor}_s{args.seed}')
    output = args.output_dir / run_name
    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config_identity = {key: value for key, value in run_args.items() if key not in ('resume', 'device', 'resume_perf_override')}
    config_identity['split_sha256'] = split_digest
    manifest = output / 'run_config.json'
    if args.resume:
        if not manifest.is_file():
            raise ValueError('Resume run_config.json is missing')
        old_config = json.loads(manifest.read_text())
        old_config.setdefault('teacher_cache_dir', None)
        if args.resume_perf_override:
            performance_keys = ('batch_size', 'max_batch_tokens', 'tail_checkpoint_segments', 'teacher_cache_dir')
            compared_old = {k: v for k, v in old_config.items() if k not in performance_keys}
            compared_new = {k: v for k, v in config_identity.items() if k not in performance_keys}
        else:
            compared_old, compared_new = old_config, config_identity
        if compared_old != compared_new:
            raise ValueError('Resume configuration or split does not match run_config.json')
        if args.resume_perf_override:
            with (output / 'resume_events.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'time_unix': time.time(), 'performance_settings': {
                    k: config_identity.get(k) for k in performance_keys}}, sort_keys=True) + '\n')
    elif manifest.exists() or (output.exists() and any(output.iterdir())):
        raise FileExistsError(f'Run directory {output} already exists; use --resume or a new output directory')
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(config_identity, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'train': len(train), 'validation': len(val), 'split_sha256': split_digest, 'run': run_args}, sort_keys=True), flush=True)
    pq = SoftPQ(args.embed_dim // args.embedding_dim, args.K, args.embedding_dim, lmbda=args.lmbda, prior_floor=args.prior_floor).to(device)
    codec = FeatureCodec(pq, OrthogonalTransform(args.embed_dim).to(device)).to(device)
    optimizer = torch.optim.Adam(codec.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    start, best = 0, float('inf')
    resume_path = output / 'training_state.pt'
    if args.resume:
        saved = torch.load(resume_path, map_location=device, weights_only=False)
        if saved['split_sha256'] != split_digest or saved['K'] != args.K or saved['embedding_dim'] != args.embedding_dim:
            raise ValueError('Resume configuration or data split differs')
        codec.load_state_dict(saved['codec'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        start, best = saved['epoch'], saved['best']
        if scheduler.last_epoch != start:
            raise ValueError(f'Checkpoint epoch {start} and scheduler epoch {scheduler.last_epoch} differ')
        history_file = output / 'history.jsonl'
        if history_file.is_file():
            lines = history_file.read_text().splitlines()
            if lines:
                previous = json.loads(lines[-1])
                if previous['epoch'] == start:
                    expected = temperature_for_epoch(start - 1, args.epochs, args.tau_start, args.tau_end)
                    if not math.isclose(previous['tau'], expected, rel_tol=1e-9, abs_tol=1e-12):
                        raise ValueError('Checkpoint epoch and recorded tau schedule differ')
        next_tau = temperature_for_epoch(start, args.epochs, args.tau_start, args.tau_end) if start < args.epochs else None
        print(f'Resumed training from completed epoch {start}; next_tau={next_tau}; scheduler_epoch={scheduler.last_epoch}; lr={optimizer.param_groups[0]["lr"]}; best validation distortion={best}', flush=True)
    else:
        initialize(codec, args, train, grids, device)
    tail = None
    if args.loss == 'delta_l_ref':
        if args.embed_dim != 1152:
            raise ValueError('Qwen3-VL-8B tail requires embed-dim 1152')
        tail = Qwen3VLVisionFrozenTail(model_path=args.model_path, slot=9, device=device, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
    teacher_cache = None
    if args.teacher_cache_dir:
        if args.loss != 'delta_l_ref' or args.tail_output != 'blocks':
            raise ValueError('Teacher cache supports delta_l_ref with block outputs only')
        from examples.orfc_2446.qwen3vl.teacher_cache import TeacherCache
        teacher_cache = TeacherCache(args.teacher_cache_dir, args.feature_dir, split_digest, args.model_path)
        print(f'Using shared teacher cache: {args.teacher_cache_dir}', flush=True)
    meta = dict(norm_mode='per_image', n_prefix=0, layer='blk08', slot=9, backbone='qwen3vl_8b_instruct', split_sha256=split_digest, training_args=run_args)
    history_path = output / 'history.jsonl'
    for epoch in range(start, args.epochs):
        start_time = time.monotonic()
        pq.temperature = temperature_for_epoch(epoch, args.epochs, args.tau_start, args.tau_end)
        codec.train()
        distortion, rate_total, tokens_total, cached_images = 0., 0., 0, 0
        batches = token_batches(train, grids, args.batch_size, args.max_batch_tokens, args.seed + epoch)
        for batch_index, batch in enumerate(batches, start=1):
            raw = read_batch(args.feature_dir, batch, device)
            optimizer.zero_grad(set_to_none=True)
            cached = teacher_cache.get(batch, device) if teacher_cache is not None else None
            if cached is not None:
                cached_images += len(batch)
            loss, dist, rate, count = compute_batch(codec, raw, tail, [grids[n] for n in batch], args, True, cached)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            optimizer.step()
            distortion += float(dist)
            rate_total += float(rate) * count
            tokens_total += count
            if batch_index == 1:
                print(f'epoch={epoch + 1} first_batch_done images={len(batch)} tokens={count} teacher_cached={cached is not None}', flush=True)
            elif batch_index % 200 == 0:
                print(f'epoch={epoch + 1} batch={batch_index}/{len(batches)} images={sum(len(b) for b in batches[:batch_index])} elapsed_s={time.monotonic() - start_time:.1f} cached_images={cached_images}', flush=True)
        scheduler.step()
        record = {'epoch': epoch + 1, 'train_dist_per_token': distortion / tokens_total, 'train_rate_bits_per_token': rate_total / tokens_total, 'tau': pq.temperature, 'batches': len(batches), 'seconds': time.monotonic() - start_time}
        if teacher_cache is not None:
            record['cached_teacher_images'] = cached_images
        if (epoch + 1) % args.val_every == 0 or epoch == 0 or epoch + 1 == args.epochs:
            codec.eval()
            dist_sum = rate_sum = val_tokens = 0
            with torch.no_grad():
                # Keep validation batch width fixed at 2 so resumed runs remain
                # comparable to the original bf16 best-checkpoint metric.
                for batch in token_batches(val, grids, 2, args.max_batch_tokens, args.seed):
                    raw = read_batch(args.feature_dir, batch, device)
                    _, dist, rate, count = compute_batch(codec, raw, tail, [grids[n] for n in batch], args, False)
                    dist_sum += float(dist)
                    rate_sum += float(rate) * count
                    val_tokens += count
            record.update(val_dist_per_token=dist_sum / val_tokens, val_rate_bits_per_token=rate_sum / val_tokens)
            if record['val_dist_per_token'] < best:
                best = record['val_dist_per_token']
                save_codec(codec, output / 'best.pt', epoch=epoch + 1, validation=record, **meta)
        save_codec(codec, output / 'last.pt', epoch=epoch + 1, **meta)
        atomic_torch_save({'codec': codec.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'best': best, 'split_sha256': split_digest, 'K': args.K, 'embedding_dim': args.embedding_dim}, resume_path)
        with history_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')
        print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
