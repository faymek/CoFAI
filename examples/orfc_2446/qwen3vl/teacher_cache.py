#!/usr/bin/env python3
"""Build/reuse a shared bf16 teacher cache for equal-token Qwen batches.

Each image is cached at its full token-bucket batch width. Incomplete batches
are recomputed by the trainer, so bf16 batch-shape differences are preserved.
The data file is memory mapped, allowing all workers to share the OS page cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from cofai.backbone.frozen_tail import Qwen3VLVisionFrozenTail
from examples.orfc_2446.qwen3vl.train_slot9 import DEFAULT_FEATURES, DEFAULT_MODEL, read_batch, split_and_grids, tail_forward, token_batches

DEFAULT_CACHE = str(Path(os.environ.get('ORFC_QWEN_TEACHER_CACHE', Path(DEFAULT_FEATURES).parent / 'blk08_teacher_blocks_bf16_b4')).expanduser())


def digest(train, val):
    return hashlib.sha256(('\n'.join(train) + '\n--val--\n' + '\n'.join(val)).encode()).hexdigest()


def grid_digest(train, grids):
    payload = ''.join(f'{name}:{grids[name][0]},{grids[name][1]},{grids[name][2]}\n' for name in train)
    return hashlib.sha256(payload.encode()).hexdigest()


def prepare(folder, features, model):
    train, val, grids = split_and_grids(features, 1152)
    split = digest(train, val)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Cache directory already contains files: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    entries, offset = {}, 0
    for i, name in enumerate(train):
        t, h, w = grids[name]
        tokens = t * h * w
        width = max(1, min(4, 10000 // tokens))
        size = tokens * 1152
        entries[name] = [offset, tokens, width, i]
        offset += size
    meta = {'version': 1, 'feature_dir': str(features.resolve()), 'model': str(model),
            'split_sha256': split, 'grid_sha256': grid_digest(train, grids),
            'slot': 9, 'tail_output': 'blocks', 'dtype': 'bf16',
            'batch_size': 4, 'max_batch_tokens': 10000, 'elements': offset, 'entries': entries}
    (folder / 'index.json').write_text(json.dumps(meta, separators=(',', ':')) + '\n')
    with (folder / 'teacher_bf16.bin').open('wb') as f:
        f.truncate(offset * 2)
    with (folder / 'written.bin').open('wb') as f:
        f.truncate(len(train))
    print(f'prepared images={len(train)} teacher_bytes={offset * 2} split={split}', flush=True)


def load_meta(folder, features):
    meta = json.loads((folder / 'index.json').read_text())
    train, val, grids = split_and_grids(features, 1152)
    if meta['version'] != 1 or meta['split_sha256'] != digest(train, val):
        raise ValueError('Teacher cache data split or format mismatch')
    if meta.get('grid_sha256') != grid_digest(train, grids):
        raise ValueError('Teacher cache grid metadata mismatch')
    if meta['feature_dir'] != str(features.resolve()) or set(meta['entries']) != set(train):
        raise ValueError('Teacher cache features differ')
    if (folder / 'teacher_bf16.bin').stat().st_size != meta['elements'] * 2:
        raise ValueError('Teacher cache byte size mismatch')
    return meta, train, grids


def worker(folder, features, model, device, shard, shards, max_batches):
    meta, train, grids = load_meta(folder, features)
    if meta['model'] != str(model):
        raise ValueError('Teacher model mismatch')
    if not 0 <= shard < shards:
        raise ValueError('Invalid shard')
    batches = token_batches(train, grids, 4, 10000, 42)[shard::shards]
    data = np.memmap(folder / 'teacher_bf16.bin', dtype=np.uint16, mode='r+', shape=(meta['elements'],))
    done = np.memmap(folder / 'written.bin', dtype=np.uint8, mode='r+', shape=(len(train),))
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    tail = Qwen3VLVisionFrozenTail(model, slot=9, device=dev, dtype=torch.bfloat16,
                                  attn_implementation='sdpa', local_files_only=True)
    written = 0
    pending_indices = []
    with torch.inference_mode():
        for i, batch in enumerate(batches, start=1):
            pending = [name for name in batch if not done[meta['entries'][name][3]]]
            if pending:
                width = meta['entries'][batch[0]][2]
                padded = batch + [batch[0]] * (width - len(batch))
                raw = read_batch(features, padded, dev)
                result = tail_forward(tail, raw, [grids[n] for n in padded], output='blocks')
                values = result.contiguous().cpu().view(torch.uint16).numpy()
                for j, name in enumerate(batch):
                    start, tokens, _, index = meta['entries'][name]
                    if done[index]:
                        continue
                    data[start:start + tokens * 1152] = values[j].reshape(-1)
                    pending_indices.append(index)
                    written += 1
            if i % 50 == 0 or i == len(batches):
                data.flush()
                done[pending_indices] = 1
                done.flush()
                pending_indices.clear()
                print(f'shard={shard}/{shards} batch={i}/{len(batches)} written={written}', flush=True)
            if max_batches and i >= max_batches:
                break
    data.flush()
    done[pending_indices] = 1
    done.flush()
    print(f'shard={shard} finished batches={min(i, len(batches))} written={written}', flush=True)


def finalize(folder, features):
    meta, train, _ = load_meta(folder, features)
    done = np.memmap(folder / 'written.bin', dtype=np.uint8, mode='r', shape=(len(train),))
    n = int(np.count_nonzero(done))
    if n != len(train):
        raise RuntimeError(f'Teacher cache incomplete: {n}/{len(train)}')
    tmp = folder / 'READY.tmp'
    tmp.write_text(meta['split_sha256'] + '\n')
    os.replace(tmp, folder / 'READY')
    print(f'teacher cache ready: {n} images, {meta["elements"] * 2 / 1024**3:.3f} GiB', flush=True)


class TeacherCache:
    def __init__(self, folder, feature_dir, split_sha256, model):
        folder = Path(folder)
        meta, _, _ = load_meta(folder, Path(feature_dir))
        if not (folder / 'READY').is_file() or (folder / 'READY').read_text().strip() != split_sha256:
            raise ValueError('Teacher cache is not ready or has the wrong split')
        if meta['model'] != str(model) or meta['tail_output'] != 'blocks':
            raise ValueError('Teacher cache has a different model or loss target')
        self.entries = meta['entries']
        self.data = np.memmap(folder / 'teacher_bf16.bin', dtype=np.uint16, mode='r', shape=(meta['elements'],))

    def get(self, names, device):
        entries = [self.entries[n] for n in names]
        if any(width != len(names) for _, _, width, _ in entries):
            return None
        result = np.stack([self.data[start:start + tokens * 1152].reshape(tokens, 1152)
                           for start, tokens, _, _ in entries])
        return torch.from_numpy(result).view(torch.bfloat16).to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'worker', 'finalize'])
    p.add_argument('--cache-dir', type=Path, default=Path(DEFAULT_CACHE))
    p.add_argument('--feature-dir', type=Path, default=Path(DEFAULT_FEATURES))
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--max-batches', type=int, default=0, help='Optional partial smoke test')
    args = p.parse_args()
    if args.action == 'prepare':
        prepare(args.cache_dir, args.feature_dir, args.model)
    elif args.action == 'worker':
        worker(args.cache_dir, args.feature_dir, args.model, args.device, args.shard, args.shards, args.max_batches)
    else:
        finalize(args.cache_dir, args.feature_dir)


if __name__ == '__main__':
    main()
