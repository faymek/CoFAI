"""Regression tests for M2446 ECVQ and M2507 shallow rate points."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cofai.latent_codecs.orfc import OrthoRotationFeatureCodec
from cofai.latent_codecs.orfc_normalization import denormalize_orfc_features, normalize_orfc_features
from cofai.latent_codecs.vq_ufc import VQUFCFeatureCodec
from cofai.utils.download import parse_manifest


def test_second_register_normalization():
    x = torch.arange(32, dtype=torch.float32).view(1, 8, 4)
    x[:, 2] += 1000
    cfg = dict(mode="split_reg2_rest", n_prefix=5)
    y, mean, std = normalize_orfc_features(x, **cfg)
    rest = torch.cat([x[:, :2], x[:, 3:]], dim=1)
    torch.testing.assert_close(mean[0], torch.stack([x[:, 2].mean(), rest.mean()]))
    torch.testing.assert_close(denormalize_orfc_features(y, mean, std, **cfg), x)
    with pytest.raises(ValueError, match="register 2"):
        normalize_orfc_features(x, mode="split_reg2_rest", n_prefix=2)


def test_ecvq_uses_separate_prior_and_preserves_nearest_neighbor_default(tmp_path):
    path = tmp_path / "ecvq.npz"
    np.savez(
        path,
        R=np.eye(2),
        codebooks=np.array([[[-1, 1], [1, -1]]]),
        pmf=np.array([[0.9, 0.1]]),
        assignment_log_prior=np.array([[-20, 0]]),
        lmbda=1.0,
        prior_floor=0.0,
    )
    plain = OrthoRotationFeatureCodec(path)
    ecvq = OrthoRotationFeatureCodec(path, ecvq=True)
    x = torch.tensor([[[-1.0, 1.0]] * 12])
    assert plain._assign_labels(x)[2].eq(0).all()
    assert ecvq._assign_labels(x)[2].eq(1).all()
    torch.testing.assert_close(ecvq.entropy_model.pmf, plain.entropy_model.pmf)
    torch.testing.assert_close(ecvq.decompress(**ecvq.compress(x))["h_hat"], ecvq(x)["h_hat"])


def test_patch_only_vqufc_checkpoint(tmp_path):
    from cofai.entropy_models.vq_ufc_model import VQUFCModel

    config = dict(
        num_embeddings=8,
        embedding_dim=2,
        num_chunks=1,
        vector_mode="legacy_sequence",
        use_transform=True,
        transform_input_tokens=8,
        transform_tokens=4,
    )
    model = VQUFCModel(**config)
    path = tmp_path / "vq.pth.tar"
    obj = dict(
        model_config=dict(**config, num_prefix_tokens=0, normalization_mode="patch_channel_rms"),
        normalization=dict(patch_channel_rms=torch.arange(1, 5).float()),
        vqvae_state_dict=model.state_dict(),
    )
    torch.save(obj, path)
    codec = VQUFCFeatureCodec(str(path))
    x = torch.ones(1, 16, 4)
    z, context = codec._prepare_input(x)
    torch.testing.assert_close(z, x / torch.arange(1, 5))
    torch.testing.assert_close(codec._restore_output(z, context), x)
    obj["model_config"]["num_prefix_tokens"] = 5
    torch.save(obj, path)
    with pytest.raises(ValueError, match="normalization_mode"):
        VQUFCFeatureCodec(str(path))


@pytest.mark.parametrize("method,count,points", [("orfc_2446", 11, 19), ("vq_ufc", 20, 40)])
def test_shallow_release_mapping(method, count, points):
    root = Path(__file__).resolve().parents[1] / "examples" / method / "shallow"
    manifest = parse_manifest(root / "weights.manifest.txt")
    assert len(manifest) == count
    assert all(x.algo == "sha256" and len(x.value) == 64 for x in manifest)
    paths, rates = set(), set()
    plans = list((root / "plan").glob("*.yaml"))
    assert len(plans) == 4
    for path in plans:
        cfg = yaml.safe_load(path.read_text())
        assert cfg["name"] == path.stem and cfg["args"]["real"]
        qwen = "mmstar" in path.name
        prefix = "qwen" if qwen else "dino"
        key = prefix + "_codec"
        assert cfg["model"][prefix + "_backbone"]["slot"] == (9 if qwen else 6)
        if method == "orfc_2446":
            field = "orfc_weights_path"
            assert cfg["model"][key]["ecvq"] is True
            assert list(cfg["multi_run"]) == list(range(1, 8 if qwen else 5))
        else:
            field = "checkpoint_path"
            assert list(cfg["multi_run"]) == [
                f"{domain}{i:02}_N{n}" for domain in ("S", "T") for i, n in enumerate((48, 72, 120, 192, 240), 1)
            ]
        for q, item in cfg["multi_run"].items():
            weight = item["model"][key][field]
            if q == next(iter(cfg["multi_run"])):
                assert cfg["model"][key][field] == weight
            paths.add(weight)
            rates.add((path.stem, str(q)))
    assert paths == {f"${{PROJECT_ROOT}}/{entry.dest}" for entry in manifest}
    with (root / "reference_results.csv").open() as f:
        refs = list(csv.DictReader(f))
    assert len(rates) == len(refs) == points
    assert rates == {(r["plan"], r["quality"]) for r in refs}
