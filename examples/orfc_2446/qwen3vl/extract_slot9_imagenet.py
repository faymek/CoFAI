#!/usr/bin/env python3
"""Extract CTC-aligned Qwen3-VL-8B slot 9 ImageNet features.

Metadata and the 4800/200 split are derived deterministically from image
headers and the exact CTC image processor. Feature extraction is resumable;
each feature is published atomically only after its grid has been verified.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE_ROOT = Path(__file__).resolve().parents[3]
PROJECT = Path(os.environ.get('PROJECT_ROOT', SOURCE_ROOT)).expanduser()
FEATURES = Path(os.environ.get('ORFC_FEATURES_ROOT', PROJECT / 'features/train')).expanduser()
DEFAULT_FEATURES = FEATURES / 'qwen3vl_8b_instruct/blk08'
DEFAULT_LIST = Path(os.environ.get('ORFC_IMAGENET_LIST', PROJECT / 'data/imagenet/imagenet_selected_pathname5000.txt')).expanduser()
DEFAULT_IMAGES = Path(os.environ.get('ORFC_IMAGENET_ROOT', PROJECT / 'data/imagenet/images/val')).expanduser()
DEFAULT_MODEL = os.environ.get('QWEN_MODEL_PATH', 'Qwen/Qwen3-VL-8B-Instruct')
MIN_PIXELS, MAX_PIXELS = 768 * 28 * 28, 1536 * 28 * 28


def write_atomic(path: Path, data: str) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(data, encoding='utf-8')
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-list', type=Path, default=DEFAULT_LIST)
    parser.add_argument('--image-root', type=Path, default=DEFAULT_IMAGES)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_FEATURES)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-count', type=int, default=200)
    parser.add_argument('--stats-only', action='store_true')
    parser.add_argument('--reuse-index', action='store_true',
                        help='Validate the existing index and do not write metadata (safe for disjoint shards)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    # Use the same processor class, pixel bounds, and smart_resize as CTC.
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True,
                                               min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                                               trust_remote_code=True).image_processor
    samples = []
    for line in args.image_list.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 2:
            raise ValueError(f'Expected <class> <basename>: {line!r}')
        cls, name = parts
        path = args.image_root / cls / (name + '.JPEG')
        if not path.is_file():
            raise FileNotFoundError(path)
        samples.append((name, path))
    names = [name for name, _ in samples]
    if len(names) != 5000 or len(set(names)) != len(names):
        raise ValueError(f'Expected 5000 unique images; got {len(names)} images, {len(set(names))} unique')
    if not 0 < args.val_count < len(samples):
        raise ValueError('Invalid validation size')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    perm = np.random.RandomState(args.seed).permutation(len(samples))
    val_names = {names[i] for i in perm[:args.val_count]}
    train_names = [n for n in names if n not in val_names]
    ordered_val_names = [n for n in names if n in val_names]
    grids = {}
    raw_sizes, grid_sizes = Counter(), Counter()
    for name, image_path in samples:
        with Image.open(image_path) as img:
            width, height = img.size
        raw_sizes[(height, width)] += 1
        resized_h, resized_w = smart_resize(height, width,
            factor=processor.patch_size * processor.merge_size,
            min_pixels=processor.size.shortest_edge, max_pixels=processor.size.longest_edge)
        grid = [1, resized_h // processor.patch_size, resized_w // processor.patch_size]
        grids[name] = grid
        grid_sizes[(grid[1], grid[2])] += 1
    lengths = [g[1] * g[2] for g in grids.values()]
    stats = {
        'images': len(samples), 'train': len(train_names), 'validation': len(ordered_val_names),
        'split_seed': args.seed, 'model': args.model, 'slot': 9, 'channels': 1152,
        'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS,
        'raw_unique_hw': len(raw_sizes), 'raw_most_common_hw': [[list(k), v] for k, v in raw_sizes.most_common(10)],
        'grid_unique_hw': len(grid_sizes), 'grid_most_common_hw': [[list(k), v] for k, v in grid_sizes.most_common(10)],
        'token_count_min': min(lengths), 'token_count_max': max(lengths),
        'token_count_mean': float(np.mean(lengths)), 'token_count_median': float(np.median(lengths)),
        'unique_token_counts': len(set(lengths)),
    }
    # Never silently mix features produced by another model, split, or grid.
    old_stats_path = args.output_dir / 'dataset_stats.json'
    old_grid_path = args.output_dir / 'grid_thw.json'
    if args.reuse_index or any(args.output_dir.glob('*.npy')):
        if not old_stats_path.exists() or not old_grid_path.exists():
            raise RuntimeError('Existing features have no provenance/grid metadata')
        old_stats = json.loads(old_stats_path.read_text(encoding='utf-8'))
        for field in ('images', 'train', 'validation', 'split_seed', 'model', 'slot',
                      'channels', 'min_pixels', 'max_pixels'):
            if old_stats.get(field) != stats[field]:
                raise RuntimeError(f'Existing features have incompatible {field}')
        if json.loads(old_grid_path.read_text(encoding='utf-8')) != grids:
            raise RuntimeError('Existing features have incompatible grid metadata')
        for filename, expected in (('train.txt', train_names), ('val.txt', ordered_val_names)):
            split_path = args.output_dir / filename
            if not split_path.exists() or split_path.read_text(encoding='utf-8').splitlines() != expected:
                raise RuntimeError(f'Existing features have incompatible {filename} sample order')
    if not args.reuse_index:
        write_atomic(args.output_dir / 'train.txt', ''.join(n + '\n' for n in train_names))
        write_atomic(args.output_dir / 'val.txt', ''.join(n + '\n' for n in ordered_val_names))
        write_atomic(args.output_dir / 'grid_thw.json', json.dumps(grids, indent=2, sort_keys=True) + '\n')
        write_atomic(args.output_dir / 'dataset_stats.json', json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2), flush=True)
    if args.stats_only:
        return

    import sys
    sys.path.insert(0, str(SOURCE_ROOT))
    import torch
    from tqdm import tqdm
    from cofai.backbone.qwen3vl import Qwen3VLBackbone
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run outside the sandbox on an assigned GPU')
    backbone = Qwen3VLBackbone(model_path=args.model, device=args.device, local_files_only=True,
                               dtype=torch.bfloat16, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, slot=9)
    # Keep the CTC backbone's cuDNN path explicit: contiguous NCDHW bf16 Conv3d
    # falls back to an extremely slow implementation with torch 2.9 + cu128.
    patch_projection = backbone.model.model.visual.patch_embed.proj
    patch_projection.to(memory_format=torch.channels_last_3d)
    if not patch_projection.weight.is_contiguous(memory_format=torch.channels_last_3d):
        raise RuntimeError('patch_embed Conv3d is not in channels_last_3d format')
    print('patch_embed.proj memory_format=channels_last_3d', flush=True)
    if backbone.slot != 9 or int(backbone.first_ds_idx) != 8:
        raise RuntimeError('Unexpected Qwen vision slot/deepstack layout')
    end = args.offset + args.limit if args.limit else None
    selected = samples[args.offset:end]
    saved, skipped = 0, 0
    with torch.inference_mode():
        for name, image_path in tqdm(selected, desc='slot9', unit='img'):
            dest = args.output_dir / (name + '.npy')
            grid = grids[name]
            if dest.exists():
                try:
                    prior = np.load(dest, mmap_mode='r')
                    valid = prior.shape == (grid[0] * grid[1] * grid[2], 1152) and prior.dtype == np.float32
                    del prior
                    if valid:
                        skipped += 1
                        continue
                except (OSError, ValueError):
                    pass
            pixels, actual_grid = backbone.prepare_image(str(image_path))
            if actual_grid.tolist() != [grid]:
                raise RuntimeError(f'{name}: processor grid {actual_grid.tolist()} != indexed grid {grid}')
            x = backbone.extract_features(pixels, actual_grid)
            if tuple(x.shape) != (1, grid[0] * grid[1] * grid[2], 1152):
                raise RuntimeError(f'{name}: unexpected feature shape {tuple(x.shape)}')
            array = np.ascontiguousarray(x[0].float().cpu().numpy())
            temp = dest.with_name(dest.name + '.tmp')
            with temp.open('wb') as f:
                np.save(f, array)
            os.replace(temp, dest)
            saved += 1
    print(f'feature_dir={args.output_dir} saved={saved} skipped={skipped}', flush=True)


if __name__ == '__main__':
    main()
