"""Fit coding PMF on training features without changing ECVQ assignment."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from examples.orfc_2446.ecvq_codec import ECVQOrthoRotationFeatureCodec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("feature_dir", type=Path)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--file-list", type=Path,
                   help="Training-only bare basenames (one per line)")
    p.add_argument("--max-distance-elements", type=int, default=50000000,
                   help="Bound groups * tokens * K during assignment")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.file_list:
        names = [line.strip() for line in args.file_list.read_text().splitlines() if line.strip()]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate entries in training file list")
        if any(Path(name).name != name or name.endswith(".npy") for name in names):
            raise ValueError("File list must contain bare feature basenames without .npy")
        files = [args.feature_dir / (name + ".npy") for name in names]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} features, first: {missing[0]}")
    else:
        if (args.feature_dir / "train.txt").exists() and (args.feature_dir / "val.txt").exists():
            raise ValueError("This feature directory has a train/val split: pass --file-list train.txt")
        files = sorted(args.feature_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(args.feature_dir)
    codec = ECVQOrthoRotationFeatureCodec(str(args.artifact)).to(args.device).eval()
    buckets = defaultdict(list)
    for feature in files:
        shape = np.load(feature, mmap_mode="r").shape
        if len(shape) != 2 or shape[1] != codec.feat_dim:
            raise ValueError(f"Unexpected feature shape {shape}: {feature}")
        buckets[shape[0]].append(feature)
    counts = torch.zeros(codec.G * codec.K, dtype=torch.int64, device=args.device)
    offsets = torch.arange(codec.G, device=args.device)[:, None] * codec.K
    with torch.no_grad():
        processed = 0
        for n_tokens, bucket in sorted(buckets.items()):
            batch_size = max(1, min(args.batch_size,
                args.max_distance_elements // (codec.G * codec.K * n_tokens)))
            for start in range(0, len(bucket), batch_size):
                batch = np.stack([np.load(f).astype(np.float32)
                                  for f in bucket[start:start + batch_size]])
                _, _, labels = codec._assign_labels(torch.from_numpy(batch).to(args.device))
                counts += torch.bincount((labels + offsets).reshape(-1), minlength=codec.G * codec.K)
                processed += len(batch)
                if processed == len(files) or processed % 800 == 0:
                    print(f"{processed}/{len(files)}", flush=True)
    counts = counts.reshape(codec.G, codec.K).cpu().numpy().astype(np.float64)
    # Positive mass for unseen labels allows coding held-out images.
    counts = np.maximum(counts, 1e-7)
    pmf = (counts / counts.sum(axis=1, keepdims=True)).astype(np.float32)
    with np.load(args.artifact, allow_pickle=False) as source:
        payload = {key: source[key] for key in source.files}
    payload.update(pmf=pmf, pmf_source=np.asarray("training_histogram"),
                   pmf_training_images=np.int32(len(files)),
                   pmf_feature_dir=np.asarray(str(args.feature_dir)),
                   pmf_file_list=np.asarray(str(args.file_list or "")))
    if args.file_list:
        payload['pmf_file_list_sha256'] = np.asarray(hashlib.sha256(args.file_list.read_bytes()).hexdigest())
    if 'source_pt' in payload:
        source_path = Path(str(payload['source_pt']))
        if source_path.is_file():
            payload['source_pt_sha256'] = np.asarray(hashlib.sha256(source_path.read_bytes()).hexdigest())
    with tempfile.NamedTemporaryFile(dir=args.artifact.parent, suffix=".npz", delete=False) as f:
        temporary = f.name
    try:
        np.savez(temporary, **payload)
        os.replace(temporary, args.artifact)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Updated PMF in {args.artifact} from {len(files)} training images", flush=True)


if __name__ == "__main__":
    main()
