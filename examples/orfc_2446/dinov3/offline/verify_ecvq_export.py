"""Compare source and exported assignments/reconstruction and real rANS round-trip."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cofai.latent_codecs.orfc_normalization import normalize_orfc_features, denormalize_orfc_features
from examples.orfc_2446.ecvq_codec import ECVQOrthoRotationFeatureCodec
from examples.orfc_2446.offline.soft_pq import load_codec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source_dir", type=Path)
    p.add_argument("artifact_dir", type=Path)
    p.add_argument("feature", type=Path)
    args = p.parse_args()
    x = torch.from_numpy(np.load(args.feature).astype(np.float32))[None]
    with torch.no_grad():
        for source in sorted(args.source_dir.glob("blk05*.pt")):
            artifact = args.artifact_dir / (source.stem + ".npz")
            ref = load_codec(str(source), device="cpu")
            actual = ECVQOrthoRotationFeatureCodec(str(artifact)).eval()
            normalized, mean, std = normalize_orfc_features(x, mode="split_reg_cls_patch", n_prefix=5)
            ref_hat, _ = ref(normalized)
            ref_labels = ref.pq._last_labels
            _, _, labels = actual._assign_labels(x)
            if not torch.equal(labels, ref_labels):
                raise AssertionError(f"assignment differs for {source.name}")
            expected = denormalize_orfc_features(ref_hat, mean, std,
                                                  mode="split_reg_cls_patch", n_prefix=5)
            packed = actual.compress(x)
            decoded = actual.decompress(**packed)["h_hat"]
            torch.testing.assert_close(decoded, expected, rtol=1e-5, atol=0.05)
            print(f"OK {source.name} labels={labels.numel()} max_abs={float((decoded-expected).abs().max()):.6g}", flush=True)


if __name__ == "__main__":
    main()
