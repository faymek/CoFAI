"""Fit an ORFC warm start using separate reg2 and remaining-token statistics."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cofai.latent_codecs.orfc_normalization import normalize_orfc_features
from cofai.ops.orfc import batched_assign, learn_pca_rotation, _pq_train_and_recon
from examples.pqfcv2.train_stage1 import finalize_opq

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
FEATURES = Path(os.environ.get('ORFC_FEATURES_ROOT', PROJECT / 'features/train')).expanduser()
CHECKPOINTS = Path(os.environ.get('ORFC_CHECKPOINTS_ROOT', PROJECT / 'weights/orfc_2446')).expanduser()
ROOT = FEATURES / 'dinov3_vitl16_ade5k_orfc_slot6'
OUT = CHECKPOINTS / 'dinov3_vitl16_ade5k_slot6'


def fit_orthogonal_opq(sample, groups, dimension, k, device):
    """ORFC alternating optimization with a numerically orthogonal R update."""
    x = torch.as_tensor(sample, device=device)
    initial, _, _ = learn_pca_rotation(x, groups, dimension, device=device, verbose=True)
    r = torch.from_numpy(initial).to(device)
    eye = torch.eye(x.shape[1], device=device)
    best, best_r, best_books, history = float('inf'), None, None, []
    for i in range(20):
        z = x @ r
        zhat, books, mse = _pq_train_and_recon(z, groups, dimension, k, 100, device)
        delta = best-mse
        history.append((float(mse),float(delta)))
        print(f'OPQ {i+1}/20 mse={mse:.8f}', flush=True)
        if mse < best:
            best, best_r, best_books = mse, r.clone(), books.clone()
        u, _, vh = torch.linalg.svd(x.T @ zhat)
        candidate = u @ vh
        if torch.linalg.det(candidate) < 0:
            u[:, -1] *= -1
            candidate = u @ vh
        # cuSOLVER's float32 singular vectors may drift enough for det(R)
        # to differ materially from 1 in 1024 dimensions. Polar refinement
        # preserves the solution while removing the numerical orthogonality error.
        for _ in range(2):
            candidate = candidate @ (1.5*eye - 0.5*(candidate.T@candidate))
        error = (candidate.T@candidate-eye).abs().max().item()
        print(f'orthogonality max_error={error:.3g}',flush=True)
        if error > 1e-5:
            raise RuntimeError(f'OPQ rotation is not sufficiently orthogonal: {error}')
        r = candidate
    return best_r.cpu().numpy(), [c.cpu().numpy() for c in best_books], history


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, required=True)
    p.add_argument('--embedding-dim', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-subvectors', type=int, default=2000000)
    p.add_argument('--sample-only', action='store_true')
    args = p.parse_args()
    split = json.loads((ROOT/'split.json').read_text())
    source = Path(split['feature_root'])
    groups = 1024//args.embedding_dim
    cap = args.max_subvectors//groups
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    sample_file = ROOT/f'opq_sample_reg2rest_n{cap}_s{args.seed}.npy'
    sample_meta = sample_file.with_suffix('.json')
    expected = {'split_sha256':split['split_sha256'], 'seed':args.seed,
                'sample_count':cap, 'norm_mode':'split_reg2_rest'}
    if sample_file.exists() or sample_meta.exists():
        if not sample_file.exists() or not sample_meta.exists() or json.loads(sample_meta.read_text()) != expected:
            raise ValueError('Existing OPQ sample is incomplete or has incompatible metadata')
        sample = np.load(sample_file)
        if sample.shape != (cap, 1024) or sample.dtype != np.float32:
            raise ValueError('OPQ sample has invalid shape or dtype')
        print(f'loaded shared training sample {sample_file}', flush=True)
    else:
        # Uniform token samples from the training images only; seed and split are saved.
        per_image = max(1, int(np.ceil(cap / len(split['train']))))
        selections = np.sort(rng.choice(len(split['train'])*per_image, cap, replace=False))
        sample = np.empty((cap, 1024), dtype=np.float32)
        offset = 0
        for name in tqdm(split['train'], desc='sample'):
            x = torch.from_numpy(np.load(source/name))[None].to(device)
            with torch.no_grad():
                y, _, _ = normalize_orfc_features(x, mode='split_reg2_rest', n_prefix=5)
            ids = rng.choice(y.shape[1], per_image, replace=False)
            lo = int(np.searchsorted(selections, offset))
            hi = int(np.searchsorted(selections, offset+per_image))
            take = selections[lo:hi] - offset
            if len(take):
                sample[lo:hi] = y[0, ids[take]].cpu().numpy()
            offset += per_image
        temporary = sample_file.with_name('.'+sample_file.name)
        with temporary.open('wb') as f:
            np.save(f, sample)
        temporary.replace(sample_file)
        sample_meta.write_text(json.dumps(expected)+'\n')
        print(f'saved shared training sample {sample_file}', flush=True)
    if args.sample_only:
        return
    rotation, books, hist = fit_orthogonal_opq(sample, groups, args.embedding_dim, args.K, device)
    rotation, books = finalize_opq(rotation, books)
    rotated = torch.from_numpy(sample).to(device) @ torch.from_numpy(rotation).to(device)
    sub = rotated.reshape(-1,groups,args.embedding_dim).permute(1,0,2).contiguous()
    labels = batched_assign(sub, torch.from_numpy(np.stack(books)).to(device), device=device)[1].cpu().numpy()
    counts = np.stack([np.bincount(g, minlength=args.K) for g in labels])
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT/f'opq_K{args.K}_e{args.embedding_dim}_reg2rest_orth_s{args.seed}.npz'
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, R=rotation, codebooks=np.stack(books), usage=counts,
             split_sha256=split['split_sha256'], norm_mode='split_reg2_rest', n_prefix=5,
             sample_count=cap, seed=args.seed, history=np.asarray(hist))
    print(f'saved {out}; samples={cap}; split={split["split_sha256"]}', flush=True)


if __name__ == '__main__':
    main()
