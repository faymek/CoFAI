#!/usr/bin/env python3
"""Build a train-only OPQ warm start for Qwen3-VL slot 9.

The OPQ alternation starts at identity and uses the original ORFC grouped
k-means/orthogonal Procrustes update. No PCA or RMS normalization is used.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import torch

from examples.orfc_2446.qwen3vl.train_slot9 import DEFAULT_FEATURES, read_batch, split_and_grids
from cofai.latent_codecs.orfc_normalization import normalize_orfc_features
from cofai.ops.orfc import batched_assign, batched_kmeans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--feature-dir', type=Path, default=Path(DEFAULT_FEATURES))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--K', type=int, required=True)
    p.add_argument('--embedding-dim', type=int, default=32)
    p.add_argument('--embed-dim', type=int, default=1152)
    p.add_argument('--samples', type=int, default=0, help='0 uses 2,000,000/G token vectors')
    p.add_argument('--opq-iters', type=int, default=20)
    p.add_argument('--kmeans-iters', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.embed_dim % args.embedding_dim or args.K < 2 or args.opq_iters < 1 or args.kmeans_iters < 1:
        raise ValueError('Invalid OPQ configuration')
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    train, val, grids = split_and_grids(args.feature_dir, args.embed_dim)
    groups = args.embed_dim // args.embedding_dim
    sample_count = args.samples or 2_000_000 // groups
    if sample_count < args.K:
        raise ValueError('Not enough sampled tokens for K')
    split_digest = hashlib.sha256(('\n'.join(train) + '\n--val--\n' + '\n'.join(val)).encode()).hexdigest()
    order = rng.permutation(len(train))
    per_image = max(1, math.ceil(sample_count / len(train)))
    samples, collected = [], 0
    for image_index, index in enumerate(order, start=1):
        raw = read_batch(args.feature_dir, [train[int(index)]], device)
        norm, _, _ = normalize_orfc_features(raw, mode='per_image')
        n = min(per_image, norm.shape[1], sample_count - collected)
        idx = rng.choice(norm.shape[1], n, replace=False)
        samples.append(norm[0, idx].cpu())
        collected += n
        if image_index % 500 == 0:
            print(f'opq_sampling images={image_index}/{len(train)} tokens={collected}/{sample_count}', flush=True)
        if collected >= sample_count:
            break
    X = torch.cat(samples).to(device)
    if X.shape[0] < args.K:
        raise ValueError('Not enough available training tokens')
    R = torch.eye(args.embed_dim, device=device)
    best_mse, best = float('inf'), None
    print(f'OPQ training samples={len(X)} groups={groups} K={args.K} d={args.embedding_dim} split={split_digest}', flush=True)
    with torch.no_grad():
        for iteration in range(args.opq_iters):
            Z = X @ R
            sub = Z.reshape(-1, groups, args.embedding_dim).permute(1, 0, 2).contiguous()
            centers = batched_kmeans(sub, args.K, max_iter=args.kmeans_iters, device=device)
            recon, labels = batched_assign(sub, centers, device=device)
            Z_hat = recon.permute(1, 0, 2).reshape(-1, args.embed_dim)
            mse = (Z - Z_hat).square().mean().item()
            if mse < best_mse:
                counts = torch.zeros(groups, args.K, device=device)
                counts.scatter_add_(1, labels, torch.ones_like(labels, dtype=counts.dtype))
                best = (R.cpu().numpy().copy(), centers.cpu().numpy().copy(), counts.cpu().numpy().copy())
                best_mse = mse
            print(f'opq_iter={iteration + 1}/{args.opq_iters} mse={mse:.8f} best={best_mse:.8f}', flush=True)
            if iteration + 1 == args.opq_iters:
                break
            U, _, Vh = torch.linalg.svd(X.T @ Z_hat, full_matrices=False)
            R = U @ Vh
            if torch.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = U @ Vh
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + '.tmp')
    with temp.open('wb') as f:
        np.savez(f, R=best[0], codebooks=best[1], usage=best[2], split_sha256=split_digest,
                 sample_count=np.int64(len(X)), seed=np.int64(args.seed),
                 opq_iters=np.int64(args.opq_iters), kmeans_iters=np.int64(args.kmeans_iters),
                 init='identity', norm_mode='per_image', slot=np.int64(9))
    os.replace(temp, args.output)
    print(f'saved OPQ warm start {args.output}', flush=True)


if __name__ == '__main__':
    main()
