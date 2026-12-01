#!/usr/bin/env python3
"""Cache the frozen DINOv3 slot-6 teacher and train PQFCv2 token adapters."""
import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cofai.backbone.timm import Dinov3TimmBackbone
from cofai.utils.utils_vqufc import split_hash
from examples.pqfcv2.grids import feature_key, load_grids, make_token_batches
from examples.pqfcv2.lists import ade_feature_name, nyu_feature_name, read_ade_names, read_nyu_relpaths
from examples.pqfcv2.stage2_model import Stage2Model, file_sha256
from examples.pqfcv2.train_stage1 import assign_batch_rope

PROJECT = Path(os.environ.get('PROJECT_ROOT', ROOT)).expanduser().resolve()
FEATURES = PROJECT / 'features/pqfcv2/dinov3_slot6'
GRIDS = PROJECT / 'features/pqfcv2/dinov3/grids.json'
BACKBONE = PROJECT / 'weights/dinov3/backbone/dinov3_vitl16_pretrain_lvd1689m.safetensors'
STAGE1 = PROJECT / 'weights/pqfcv2/dinov3/stage1_K256_e32_postln_l10_lr1e-3_slot6/stage1_K256_e32.npz'
RMS_META = PROJECT / 'weights/pqfcv2/dinov3/prefix_position_patch_rms_s42_slot6.npz.json'


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'cache', 'finalize', 'probe', 'train'])
    p.add_argument('--feature-root', type=Path, default=FEATURES)
    p.add_argument('--grids', type=Path, default=GRIDS)
    p.add_argument('--backbone', type=Path, default=BACKBONE)
    p.add_argument('--stage1', type=Path, default=STAGE1)
    p.add_argument('--rms-meta', type=Path, default=RMS_META)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-val', type=int, default=50)
    p.add_argument('--latent-tokens', type=int, default=72)
    p.add_argument('--block-tokens', type=int, default=241)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--max-batch-tokens', type=int, default=12000)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--lmbda', type=float, default=10.)
    p.add_argument('--temperature', type=float, default=.5)
    p.add_argument('--group-chunk', type=int, default=8)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-files', type=int, default=0)
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def samples(a):
    ade = read_ade_names(ROOT / 'examples/vq_ufc/dinov3/data_lists/ade_1w.txt')
    nyu = read_nyu_relpaths(ROOT / 'examples/vq_ufc/dinov3/data_lists/nyu_train_1w.txt')
    return ([a.feature_root / 'ade' / ade_feature_name(x) for x in ade] +
            [a.feature_root / 'nyu' / (Path(nyu_feature_name(x)).stem + '.npy') for x in nyu])


def split(a, files):
    order = np.random.RandomState(a.seed).permutation(len(files))
    val = [files[i] for i in order[:a.n_val]]
    train = [files[i] for i in order[a.n_val:]]
    expected = json.loads(a.rms_meta.read_text())
    if a.seed != expected['seed'] or a.n_val != expected['n_val'] or split_hash(train, a.feature_root) != expected['split_sha256']:
        raise ValueError('split does not match the Stage 1 RMS training split')
    return train, val


def manifest(a, files, grids):
    if set(feature_key(p, a.feature_root) for p in files) != set(grids):
        raise ValueError('grid manifest does not match the 20k feature list')
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing features: {missing[:3]}')
    fingerprint = hashlib.sha256()
    for path in files:
        key = feature_key(path, a.feature_root)
        stat = path.stat()
        fingerprint.update(f'{key}\0{stat.st_size}\0{stat.st_mtime_ns}\n'.encode())
    train, val = split(a, files)
    return {'version': 1, 'feature_root': str(a.feature_root.resolve()),
            'backbone_sha256': file_sha256(a.backbone), 'grid_sha256': file_sha256(a.grids),
            'feature_stat_sha256': fingerprint.hexdigest(),
            'train_split_sha256': split_hash(train, a.feature_root), 'n_val': len(val),
            'feature_count': len(files), 'shards': a.shards, 'slot': 6, 'dtype': 'float32'}


def cache_path(a, feature):
    return a.feature_root / 'teacher_postln' / feature_key(feature, a.feature_root)


def load_batch(paths, device):
    return torch.from_numpy(np.stack([np.load(p, allow_pickle=False) for p in paths])).to(device)


def build_tail(a, device):
    backbone = Dinov3TimmBackbone(model_size='large', img_size=512, patch_size=16,
        dynamic_size=True, slot=6, n_last_blocks=1, cast_dtype='float32', pretrained=False,
        ckpt_path=str(a.backbone), device=str(device)).eval()
    tail = backbone.build_frozen_tail(5, (14, 14), device)
    del backbone
    return tail


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)


def save_checkpoint(path, checkpoint):
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def validate_features(a, files, grids):
    for path in tqdm(files, desc='validate extracted features', mininterval=30):
        grid = grids[feature_key(path, a.feature_root)]
        expected = (5 + grid[0] * grid[1], 1024)
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.shape != expected or array.dtype != np.float32 or path.stat().st_size < array.offset + array.nbytes:
            raise ValueError(f'invalid or incomplete feature {path}: {array.shape} {array.dtype}, expected {expected} float32')
        del array


def cache_worker(a, files, grids, meta):
    if not 0 <= a.shard < a.shards:
        raise ValueError('invalid shard')
    device = torch.device(a.device)
    tail = build_tail(a, device)
    selected = [p for i, p in enumerate(files) if i % a.shards == a.shard and not cache_path(a, p).is_file()]
    batches = make_token_batches(selected, a.feature_root, grids, 5, a.batch_size, a.seed, a.max_batch_tokens)
    with torch.inference_mode():
        for paths in tqdm(batches, desc=f'teacher shard {a.shard}'):
            # Narrow a batch on OOM; never omit an image.
            width = len(paths)
            while True:
                try:
                    for start in range(0, len(paths), width):
                        sub = paths[start:start + width]
                        assign_batch_rope(tail, [grids[feature_key(p, a.feature_root)] for p in sub])
                        x = load_batch(sub, device)
                        out = tail(x).float().cpu().numpy()
                        for p, y in zip(sub, out):
                            dest = cache_path(a, p); dest.parent.mkdir(parents=True, exist_ok=True)
                            tmp = dest.with_suffix(f'.{os.getpid()}.tmp')
                            with open(tmp, 'wb') as f: np.save(f, y)
                            os.replace(tmp, dest)
                        del x, out
                    break
                except torch.cuda.OutOfMemoryError:
                    if 'x' in locals(): del x
                    if 'out' in locals(): del out
                    if width == 1: raise
                    width = max(1, width // 2)
                    torch.cuda.empty_cache()
                    print(f'cache OOM: retry batch with width={width}', flush=True)
    write_json(a.feature_root / 'teacher_postln' / f'shard_{a.shard}.json', meta)


def run_batch(a, model, tail, paths, grids, device, backward, divisor, offload=False):
    x = load_batch(paths, device)
    teacher = load_batch([cache_path(a, p) for p in paths], device)
    assign_batch_rope(tail, [grids[feature_key(p, a.feature_root)] for p in paths])
    with torch.autograd.graph.save_on_cpu(pin_memory=True) if offload and backward else nullcontext():
        if backward:
            y, bits = model.train_forward(x, a.temperature, a.group_chunk, use_checkpoint=False)
        else:
            out = model(x); y = out['h_hat']
            bits = -torch.log2(out['likelihoods']['pq'].clamp_min(1e-12)).sum()
        student = tail(y)
        distortion = (teacher - student.float()).square().sum()
        loss = bits + a.lmbda * distortion
    if not torch.isfinite(loss):
        raise ValueError(f'non-finite training loss for {paths[0]}')
    if backward: (loss / divisor).backward()
    return np.array([float(loss.detach()), float(bits.detach()), float(distortion.detach())])


def safe_batch(a, model, tail, paths, grids, device, optimizer, backward, limits):
    grid = grids[feature_key(paths[0], a.feature_root)]
    count = 5 + grid[0] * grid[1]
    width = min(len(paths), limits.get(count, len(paths)))
    offload = limits.get((count, 'offload'), False)
    while True:
        try:
            if backward: optimizer.zero_grad(set_to_none=True)
            sums = np.zeros(3)
            for start in range(0, len(paths), width):
                sub = paths[start:start + width]
                sums += run_batch(a, model, tail, sub, grids, device, backward, len(paths), offload)
            if backward:
                torch.nn.utils.clip_grad_norm_(list(model.analysis.parameters()) + list(model.synthesis.parameters()), 1.)
                optimizer.step()
            return sums
        except torch.cuda.OutOfMemoryError:
            if backward: optimizer.zero_grad(set_to_none=True)
            if width == 1:
                if not backward or offload:
                    print('OOM on a single sample: ' + str(paths[0]), flush=True)
                    raise
                offload = True
                limits[(count, 'offload')] = True
                torch.cuda.empty_cache()
                print(f'single-sample OOM: retry {count} tokens with saved activations on CPU', flush=True)
                continue
            width = max(1, width // 2)
            limits[count] = width
            torch.cuda.empty_cache()
            print(f'train OOM: retry batch with width={width}', flush=True)


def main():
    a = arguments(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    a.feature_root = a.feature_root.resolve()
    files, grids = samples(a), load_grids(a.grids)
    meta = manifest(a, files, grids)
    meta_path = a.feature_root / 'teacher_postln' / 'manifest.json'
    ready_path = a.feature_root / 'teacher_postln' / 'ready.json'
    if a.action == 'prepare':
        if meta_path.exists() and json.loads(meta_path.read_text()) != meta: raise ValueError('teacher manifest mismatch')
        validate_features(a, files, grids)
        write_json(meta_path, meta); print(json.dumps(meta), flush=True); return
    if not meta_path.exists() or json.loads(meta_path.read_text()) != meta: raise ValueError('prepare teacher manifest first')
    if a.action == 'cache': cache_worker(a, files, grids, meta); return
    if a.action == 'finalize':
        for i in range(a.shards):
            marker = meta_path.parent / f'shard_{i}.json'
            if not marker.exists() or json.loads(marker.read_text()) != meta: raise ValueError(f'incomplete shard {i}')
        missing = [str(p) for p in files if not cache_path(a, p).is_file()]
        if missing: raise ValueError(f'{len(missing)} teacher files missing: {missing[:3]}')
        write_json(ready_path, meta); print('teacher cache ready', flush=True); return
    if not ready_path.exists() or json.loads(ready_path.read_text()) != meta: raise ValueError('teacher cache is not finalized')
    if a.output_dir is None: raise ValueError('--output-dir is required')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    train, val = split(a, files)
    if a.max_files: train = train[:a.max_files]
    device = torch.device(a.device)
    tail = build_tail(a, device)
    model = Stage2Model(a.stage1, a.block_tokens, a.latent_tokens).to(device)
    optimizer = torch.optim.AdamW(list(model.analysis.parameters()) + list(model.synthesis.parameters()), lr=a.lr)
    s_hash, b_hash = file_sha256(a.stage1), meta['backbone_sha256']
    epoch0, best = 0, float('inf')
    if a.resume:
        ck = torch.load(a.output_dir / 'last.pt', map_location=device, weights_only=False)
        if (ck['stage1_sha256'], ck['backbone_sha256'], ck['block_tokens'], ck['latent_tokens'], ck['args']['lmbda']) != (s_hash, b_hash, a.block_tokens, a.latent_tokens, a.lmbda):
            raise ValueError('resume configuration mismatch')
        for key in ('lr', 'temperature', 'group_chunk', 'max_files', 'batch_size', 'max_batch_tokens', 'seed', 'n_val'):
            if ck['args'][key] != getattr(a, key): raise ValueError(f'resume setting differs: {key}')
        if ck['teacher_manifest'] != meta: raise ValueError('teacher data changed since checkpoint')
        model.analysis.load_state_dict(ck['analysis']); model.synthesis.load_state_dict(ck['synthesis'])
        optimizer.load_state_dict(ck['optimizer']); epoch0, best = ck['epoch'], ck['best']
    if a.action == 'probe':
        buckets = {}
        for path in train:
            h, w = grids[feature_key(path, a.feature_root)]; count = 5 + h*w
            buckets.setdefault(count, []).append(path)
        for target in (645, 1205, 1381, 2005, 4005):
            choices = [k for k, v in buckets.items() if len(v) >= 2]
            count = min(choices, key=lambda x: abs(x - target))
            for width in (1, 2, 4, 8, 16):
                paths = buckets[count][:width]
                if len(paths) != width: continue
                torch.cuda.reset_peak_memory_stats(device); start = time.monotonic()
                try:
                    optimizer.zero_grad(set_to_none=True)
                    vals = run_batch(a, model, tail, paths, grids, device, True, width)
                    torch.cuda.synchronize(device)
                    print(json.dumps({'tokens': count, 'batch': width, 'seconds': time.monotonic()-start,
                        'peak_gib': torch.cuda.max_memory_allocated(device)/2**30,
                        'bits': vals[1], 'distortion': vals[2], 'lambda_dist_over_bits': a.lmbda*vals[2]/max(vals[1],1e-12)}), flush=True)
                except torch.cuda.OutOfMemoryError:
                    print(json.dumps({'tokens': count, 'batch': width, 'oom': True}), flush=True)
                    optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache(); break
        count = max(buckets)
        try:
            torch.cuda.reset_peak_memory_stats(device); start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            vals = run_batch(a, model, tail, buckets[count][:1], grids, device, True, 1)
            torch.cuda.synchronize(device)
            print(json.dumps({'largest_tokens':count, 'batch':1, 'seconds':time.monotonic()-start,
                'peak_gib':torch.cuda.max_memory_allocated(device)/2**30}), flush=True)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({'largest_tokens':count, 'batch':1, 'oom':True}), flush=True)
            optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        if a.latent_tokens == 72:
            limits, rows = {}, []
            warmup = make_token_batches(train[:512], a.feature_root, grids, 5, a.batch_size, a.seed, a.max_batch_tokens)
            for paths in warmup[:64]:
                vals = safe_batch(a, model, tail, paths, grids, device, optimizer, True, limits)
                rows.append(vals)
            for name, subset in [('first', rows[:8]), ('last', rows[-8:])]:
                vals = np.stack(subset).sum(axis=0)
                print(json.dumps({'warmup': name, 'batches': len(subset), 'bits': vals[1],
                    'distortion': vals[2], 'lambda_dist_over_bits': a.lmbda*vals[2]/max(vals[1],1e-12)}), flush=True)
        return
    limits = {}
    for epoch in range(epoch0, a.epochs):
        model.train(); total = np.zeros(3); start = time.monotonic()
        batches = make_token_batches(train, a.feature_root, grids, 5, a.batch_size, a.seed + epoch, a.max_batch_tokens)
        for paths in tqdm(batches, desc=f'N{a.latent_tokens} epoch {epoch+1}', mininterval=30):
            total += safe_batch(a, model, tail, paths, grids, device, optimizer, True, limits)
        model.eval(); vt = np.zeros(3)
        with torch.no_grad():
            for paths in make_token_batches(val, a.feature_root, grids, 5, a.batch_size, a.seed, a.max_batch_tokens):
                vt += safe_batch(a, model, tail, paths, grids, device, optimizer, False, limits)
        total /= len(train); vt /= len(val); improved = vt[0] < best; best = min(best, vt[0])
        ck = {'version': 1, 'epoch': epoch+1, 'stage1_sha256': s_hash, 'backbone_sha256': b_hash,
              'block_tokens': a.block_tokens, 'latent_tokens': a.latent_tokens, 'analysis': model.analysis.state_dict(),
              'synthesis': model.synthesis.state_dict(), 'optimizer': optimizer.state_dict(), 'best': best,
              'teacher_manifest': meta,
              'args': {k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()}}
        save_checkpoint(a.output_dir / 'last.pt', ck)
        if improved: save_checkpoint(a.output_dir / 'best.pt', ck)
        row = {'epoch':epoch+1, 'train_loss_bits_distortion':total.tolist(), 'val_loss_bits_distortion':vt.tolist(),
               'best':best, 'seconds':time.monotonic()-start, 'peak_gib':torch.cuda.max_memory_allocated(device)/2**30}
        with (a.output_dir / 'history.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__': main()
