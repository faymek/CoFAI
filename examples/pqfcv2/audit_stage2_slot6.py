#!/usr/bin/env python3
"""Audit a completed slot-6 adapter and check a real-feature rANS round trip."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.pqfcv2.stage2_model import Pqfcv2Stage2Codec, file_sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--project-root', type=Path, default=Path(os.environ.get('PROJECT_ROOT', ROOT)))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    base = a.project_root.expanduser().resolve()
    stage1 = base/'weights/pqfcv2/dinov3/stage1_K256_e32_postln_l10_lr1e-3_slot6/stage1_K256_e32.npz'
    backbone = base/'weights/dinov3/backbone/dinov3_vitl16_pretrain_lvd1689m.safetensors'
    directory = base/f'weights/pqfcv2/dinov3/stage2_slot6_20k/N{a.n}_L10'
    checkpoint_path = directory/'best.pt'
    rows = [json.loads(line) for line in (directory/'history.jsonl').read_text().splitlines() if line]
    if len(rows) != 8 or [row['epoch'] for row in rows] != list(range(1, 9)):
        raise ValueError('training must have eight complete, ordered epochs')
    for row in rows:
        for key in ('train_loss_bits_distortion', 'val_loss_bits_distortion'):
            if len(row[key]) != 3 or not all(math.isfinite(x) for x in row[key]):
                raise ValueError(f'non-finite {key} at epoch {row["epoch"]}')
    ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    best = min(rows, key=lambda row: row['val_loss_bits_distortion'][0])
    if ck['latent_tokens'] != a.n or ck['block_tokens'] != 241 or ck['epoch'] != best['epoch']:
        raise ValueError('checkpoint dimensions or best epoch do not match history')
    if not math.isclose(ck['best'], best['val_loss_bits_distortion'][0], rel_tol=1e-7):
        raise ValueError('checkpoint best objective differs from history')
    if ck['stage1_sha256'] != file_sha256(stage1) or ck['backbone_sha256'] != file_sha256(backbone):
        raise ValueError('stage-1 or backbone hash mismatch')
    for state in (ck['analysis'], ck['synthesis']):
        if not all(torch.isfinite(t).all().item() for t in state.values()):
            raise ValueError('non-finite checkpoint tensor')

    codec = Pqfcv2Stage2Codec(stage1, checkpoint_path).eval()
    feature = base/'features/pqfcv2/dinov3_slot6/ade/ADE_train_00000003.npy'
    x = torch.from_numpy(np.load(feature, allow_pickle=False)).unsqueeze(0)
    with torch.no_grad():
        # Capture the *actual labels used by compress*. Comparing two separately
        # executed assignments conflates encoder repeatability with rANS fidelity.
        original_assign = codec.hard_labels
        captured = []
        def capture_assign(y):
            labels = original_assign(y)
            captured.append(labels)
            return labels
        codec.hard_labels = capture_assign
        coded = codec.compress(x)
        codec.hard_labels = original_assign
        if len(captured) != 1:
            raise ValueError('expected exactly one assignment during compression')
        expected = codec.decode_labels(captured[0], x.shape[0], coded['pstate']['latent_length'], x.shape[1])
        actual = codec.decompress(**coded)['h_hat']
        independent = codec(x)['h_hat']
    difference = float((expected - actual).abs().max())
    independent_difference = float((independent - actual).abs().max())
    if not torch.isfinite(actual).all() or difference != 0.0:
        raise ValueError(f'real-feature bitstream round trip failed: {difference}')

    grid_root = base/'features/pqfcv2/dinov3'
    split = json.loads((grid_root/'split.json').read_text())
    grid = json.loads((grid_root/'grids.json').read_text())['features']
    split_hash = hashlib.sha256('\n'.join(split['train']).encode()).hexdigest()
    if split_hash != ck['teacher_manifest']['train_split_sha256']:
        raise ValueError('validation grid split does not match the training checkpoint')
    counts = [5 + grid[key][0]*grid[key][1] for key in split['validation']]
    values = best['val_loss_bits_distortion']
    audit = {'n': a.n, 'checkpoint': str(checkpoint_path), 'checkpoint_sha256': file_sha256(checkpoint_path),
             'stage1_sha256': ck['stage1_sha256'], 'backbone_sha256': ck['backbone_sha256'],
             'epochs_completed': len(rows), 'best_epoch': ck['epoch'],
             'first_epoch_val': rows[0]['val_loss_bits_distortion'], 'best_val': values,
             'val_loss_reduction_fraction': 1-values[0]/rows[0]['val_loss_bits_distortion'][0],
             'validation_samples': len(counts),
             'postln_all_mse': values[2]/((sum(counts)/len(counts))*1024),
             'lambda_dist_over_bits': ck['args']['lmbda']*values[2]/values[1],
             'roundtrip_feature': str(feature), 'roundtrip_max_abs_difference': difference,
             'roundtrip_reference': 'labels emitted by the same compress call',
             'independent_forward_max_abs_difference': independent_difference,
             'roundtrip_rans_bytes': sum(len(stream[0]) for stream in coded['strings']['pq'])}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(a.output.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(audit, indent=2)+'\n'); os.replace(tmp, a.output)
    print(json.dumps(audit), flush=True)


if __name__ == '__main__': main()
