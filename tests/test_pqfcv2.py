"""PQFCv2 codec round trips and artifact validation."""

import numpy as np
import pytest
import torch

from cofai.engine.bitrate import bits_from_coded_unit
from cofai.engine.registry import instantiate_class
from cofai.latent_codecs.pqfcv2 import Pqfcv2Stage2Codec


CODEC = "cofai.latent_codecs.pqfcv2.Pqfcv2Stage2Codec"


def _artifact(tmp_path, slot=6, **changes):
    rng = np.random.default_rng(42)
    prefix = 0 if slot == 9 else 5
    data = {
        "format_version": 1,
        "slot": slot,
        "block_tokens": 8,
        "latent_tokens": 4,
        "n_prefix": prefix,
        "K": 8,
        "embedding_dim": 2,
        "R": np.eye(4)[::-1],
        "codebooks": rng.normal(size=(2, 8, 2)),
        "pmf": np.arange(1, 17).reshape(2, 8),
        "patch_channel_rms": np.arange(1, 5),
        "analysis.proj.weight": np.eye(4, 8),
        "analysis.proj.bias": np.zeros(4),
        "synthesis.proj.weight": np.eye(8, 4),
        "synthesis.proj.bias": np.zeros(8),
    }
    if prefix:
        data["prefix_position_channel_rms"] = np.arange(1, 21).reshape(prefix, 4)
    data.update(changes)
    path = tmp_path / "codec.npz"
    np.savez(path, **data)
    return path


@pytest.mark.parametrize("slot", [6, 24, 9])
@pytest.mark.parametrize("length", [8, 17])
@torch.inference_mode()
def test_real_and_estimated_paths(tmp_path, slot, length):
    path = _artifact(tmp_path, slot)
    codec = instantiate_class(dict(type=CODEC, slot=slot, weights_path=path))
    h = torch.randn(2, length, 4)
    estimated = codec(h)
    packet = codec.compress(h)
    decoded = codec.decompress(**packet)["h_hat"]
    n = 4 * ((length + 7) // 8)
    assert packet["pstate"]["latent_length"] == n
    assert estimated["likelihoods"]["pq"].shape == (2, 2 * n)
    assert bits_from_coded_unit(packet)["pq"] > 0
    assert decoded.shape == h.shape and torch.equal(decoded, estimated["h_hat"])
    # Independent nearest-neighbor reference for the first four tokens of each block.
    with np.load(path) as data:
        rms = np.broadcast_to(data["patch_channel_rms"], h.shape).copy()
        if slot != 9:
            rms[:, :5] = data["prefix_position_channel_rms"]
        x = (h.numpy() / rms) @ data["R"]
        v = x.reshape(2, length, 2, 2)
        cb = data["codebooks"]
        labels = ((v[..., None, :] - cb) ** 2).sum(-1).argmin(-1)
        expected = cb[np.arange(2), labels].reshape(h.shape) @ data["R"].T * rms
        expected[:, np.arange(length) % 8 >= 4] = 0
        np.testing.assert_allclose(decoded.numpy(), expected, rtol=1e-6)
    packet["pstate"]["latent_length"] += 1
    with pytest.raises(ValueError, match="latent length"):
        codec.decompress(**packet)


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 2},
        {"latent_tokens": 9},
        {"pmf": np.zeros((2, 8))},
        {"patch_channel_rms": np.zeros(4)},
        {"R": np.eye(3)},
        {"analysis.proj.bias": np.full(4, np.nan)},
    ],
)
def test_invalid_artifacts(tmp_path, change):
    with pytest.raises(ValueError):
        Pqfcv2Stage2Codec(_artifact(tmp_path, **change), slot=6)


def test_wrong_layer(tmp_path):
    with pytest.raises(ValueError, match="slot"):
        Pqfcv2Stage2Codec(_artifact(tmp_path), slot=24)
