#!/usr/bin/env python3
"""Verify a fitted Qwen slot-9 artifact against its best checkpoint."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from cofai.latent_codecs.orfc_normalization import normalize_orfc_features, denormalize_orfc_features
from examples.orfc_2446.ecvq_codec import ECVQOrthoRotationFeatureCodec
from examples.orfc_2446.offline.soft_pq import load_codec


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('artifact', type=Path)
    p.add_argument('feature_dir', type=Path)
    p.add_argument('train_list', type=Path)
    args = p.parse_args()
    names = [s.strip() for s in args.train_list.read_text().splitlines() if s.strip()]
    if len(names) != 4800 or len(set(names)) != 4800:
        raise ValueError('Expected 4800 unique training images')
    with np.load(args.artifact, allow_pickle=False) as d:
        if (str(d['norm_mode']) != 'per_image' or int(d['n_prefix']) != 0
                or int(d['slot']) != 9 or str(d['layer']) != 'blk08'
                or str(d['pmf_source']) != 'training_histogram'
                or int(d['pmf_training_images']) != 4800
                or str(d['pmf_file_list_sha256']) != sha(args.train_list)
                or str(d['source_pt_sha256']) != sha(args.checkpoint)):
            raise ValueError('Artifact checkpoint, split, or coding-PMF provenance mismatch')
    ref = load_codec(str(args.checkpoint), device='cpu')
    actual = ECVQOrthoRotationFeatureCodec(str(args.artifact)).cpu().eval()
    for name in (names[0], names[len(names) // 2]):
        x = torch.from_numpy(np.load(args.feature_dir / (name + '.npy')).astype(np.float32))[None]
        with torch.inference_mode():
            normalized, mean, std = normalize_orfc_features(x, mode='per_image')
            ref_hat, _ = ref(normalized)
            ref_labels = ref.pq._last_labels
            _, _, labels = actual._assign_labels(x)
            if not torch.equal(labels, ref_labels):
                raise AssertionError(f'ECVQ labels differ for {name}: {(labels != ref_labels).sum().item()}')
            expected = denormalize_orfc_features(ref_hat, mean, std, mode='per_image')
            unit = actual.compress(x)
            decoded = actual.decompress(**unit)['h_hat']
            torch.testing.assert_close(decoded, expected, rtol=1e-5, atol=1e-3)
        print(f'verified {name} labels={labels.numel()} max_abs={(decoded-expected).abs().max().item():.6g}', flush=True)
    print(f'verified provenance and true rANS round trip: {args.artifact}', flush=True)


if __name__ == '__main__':
    main()
