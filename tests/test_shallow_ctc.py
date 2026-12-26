"""Regression tests for M2446 ECVQ and M2507 shallow rate points."""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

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


@pytest.mark.parametrize("method,manifest,points,files", [
    ("orfc_2446", "ctc.manifest.txt", 35, 19),
    ("vq_ufc", "ctc.manifest.txt", 72, 36),
    ("pqfcv2", "pqfcv2.manifest.txt", 45, 21),
])
def test_ctc_plans(method, manifest, points, files):
    repo = Path(__file__).resolve().parents[1]
    base = repo / "examples" / method
    entries = parse_manifest(base / manifest)
    assert len(entries) == files
    paths = []
    env = dict(os.environ, PYTHON_BIN=sys.executable, DRY_RUN="1", GPU_IDS="0,1", TASK="all", BLOCK="all")
    preview = subprocess.check_output(["bash", str(base / "scripts/run_eval_ctc.sh")], env=env, text=True)
    plans = [Path(shlex.split(line)[4]) for line in preview.splitlines() if line.startswith("CUDA_VISIBLE_DEVICES=")]
    assert len(set(plans)) == len(plans) == 6
    for plan in plans:
        with initialize_config_dir(config_dir=str(plan.parent), version_base=None):
            cfg = compose(config_name=plan.stem, overrides=[f"hydra.searchpath=[file://{repo}/conf]", "+PROJECT_ROOT=."])
        assert cfg.name == plan.stem and cfg.args.real
        prefix = "qwen" if "mmstar" in cfg.name else "dino"
        slot = cfg.model[prefix + "_backbone"].slot
        assert f"-slot{slot}__" in cfg.name
        for patch in cfg.multi_run.values():
            codec = patch.model[prefix + "_codec"]
            paths.extend(Path(v) for k, v in codec.items() if k.endswith("_path"))
    assert len(paths) == points
    assert set(paths) == {Path(e.dest) for e in entries}
