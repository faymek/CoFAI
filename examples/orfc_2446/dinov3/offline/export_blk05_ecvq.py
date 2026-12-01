"""Export original blk05 checkpoints, retaining ECVQ assignment semantics."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from examples.orfc_2446.offline.soft_pq import load_codec


def export_checkpoint(source: Path, destination: Path, norm_mode: str, n_prefix: int,
                      backbone: str, layer: str, slot: int):
    codec = load_codec(str(source), device="cpu")
    pq = codec.pq
    if codec.transform is None or not hasattr(codec.transform, "get_rotation"):
        raise ValueError(f"Expected an orthogonal transform: {source}")
    with torch.no_grad():
        rotation = codec.transform.get_rotation().cpu().numpy()
        books = pq.codebooks.cpu().numpy()
        if pq.use_rate:
            log_prior = pq.log_prior.cpu().numpy()
            pmf = torch.softmax(pq.log_prior, dim=-1).cpu().numpy()
            pmf = (1 - pq.prior_floor) * pmf + pq.prior_floor / pq.K
        else:
            log_prior = np.zeros((pq.G, pq.K), dtype=np.float32)
            pmf = np.full((pq.G, pq.K), 1 / pq.K, dtype=np.float32)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, R=rotation, codebooks=books, pmf=pmf,
             assignment_log_prior=log_prior, lmbda=np.float32(pq.lmbda),
             prior_floor=np.float32(pq.prior_floor), norm_mode=norm_mode,
             n_prefix=np.int32(n_prefix), source_pt=str(source),
             backbone=backbone, layer=layer, slot=np.int32(slot),
             pmf_source="learned_prior" if pq.use_rate else "uniform")
    print(f"{source.name} -> {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--norm-mode", default="split_reg_cls_patch")
    parser.add_argument("--n-prefix", type=int, default=5)
    parser.add_argument("--backbone", default="dinov3_vitl16")
    parser.add_argument("--layer", default="blk05")
    parser.add_argument("--slot", type=int, default=6)
    parser.add_argument("--pattern", default="blk05*.pt")
    parser.add_argument("--force", action="store_true",
                        help="Replace existing artifacts (including fitted PMFs)")
    args = parser.parse_args()
    sources = sorted(args.input_dir.glob(args.pattern))
    if not sources:
        raise FileNotFoundError(f"No checkpoints matching {args.pattern} in {args.input_dir}")
    for source in sources:
        destination = args.output_dir / (source.stem + ".npz")
        if destination.exists() and not args.force:
            print(f"[skip] {destination}", flush=True)
            continue
        export_checkpoint(source, destination,
                          args.norm_mode, args.n_prefix, args.backbone,
                          args.layer, args.slot)


if __name__ == "__main__":
    main()
