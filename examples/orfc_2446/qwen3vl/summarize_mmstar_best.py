#!/usr/bin/env python3
"""Summarize complete Qwen slot-9 ORFC MMStar real-bitstream evaluations."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[3])).expanduser()
CHECKPOINTS = Path(os.environ.get('ORFC_CHECKPOINTS_ROOT', PROJECT / 'weights/orfc_2446')).expanduser()
WEIGHTS = CHECKPOINTS / 'qwen3vl_8b_instruct_slot9'
DEFAULT_RESULTS = PROJECT / 'logs/orfc_2446/qwen3vl_slot9/mmstar_ctc_imagenet4800'
CONFIGS = [(2, 32), (4, 64), (4, 32), (8, 32), (16, 32), (32, 32), (256, 32)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-dir', type=Path, default=DEFAULT_RESULTS)
    p.add_argument('--allow-partial', action='store_true')
    args = p.parse_args()
    rows, missing = [], []
    for K, e in CONFIGS:
        name = f'mmstar__qwen3vl-8b-slot9__ORFC-K{K}e{e}-l0p5__vqa'
        result_path = args.result_dir / name / 'result.json'
        run = WEIGHTS / f'blk08_K{K}_e{e}_lmbda0.5_lr0.0003_delta_l_ref_blocks_pf0.0_s42'
        ckpt, artifact = run / 'best.pt', run / 'ctc_imagenet4800/best.npz'
        if not result_path.is_file() or not artifact.is_file():
            missing.append(name)
            continue
        record = json.loads(result_path.read_text())
        metric = record['results']
        if len(record.get('records', [])) != 1500 or not all(math.isfinite(metric[k]) for k in ('bpfp', 'bpp', 'vqa_accuracy')):
            missing.append(name)
            continue
        meta = torch.load(ckpt, map_location='cpu', weights_only=False)
        with np.load(artifact, allow_pickle=False) as a:
            images = int(a['pmf_training_images'])
            pmf_source = str(a['pmf_source'])
            source_hash = str(a['source_pt_sha256'])
            split_hash = str(a['pmf_file_list_sha256'])
        rows.append({'K': K, 'e': e, 'G': int(meta['G']), 'lambda': float(meta['lmbda']),
                     'best_epoch': int(meta['epoch']), 'mmstar_samples': 1500,
                     'bpfp': float(metric['bpfp']), 'bpp': float(metric['bpp']),
                     'accuracy_percent': float(metric['vqa_accuracy']),
                     'bpp_codes': float(metric.get('bpp_orfc', 0)),
                     'bpp_norm_stats': float(metric.get('bpp_orfc_stats', 0)),
                     'pmf_source': pmf_source, 'pmf_training_images': images,
                     'source_sha256': source_hash, 'train_list_sha256': split_hash,
                     'checkpoint': str(ckpt), 'artifact': str(artifact), 'result': str(result_path)})
    if missing and not args.allow_partial:
        raise RuntimeError(f'Missing or incomplete results: {missing}')
    rows.sort(key=lambda row: row['bpp'])
    args.result_dir.mkdir(parents=True, exist_ok=True)
    (args.result_dir / 'summary.json').write_text(json.dumps({'results': rows, 'missing': missing}, indent=2) + '\n')
    if rows:
        with (args.result_dir / 'summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(f"K{row['K']}e{row['e']} best={row['best_epoch']} bpp={row['bpp']:.4f} accuracy={row['accuracy_percent']:.2f}%")
    print(f'{len(rows)}/{len(CONFIGS)} complete; output={args.result_dir}', flush=True)


if __name__ == '__main__':
    main()
