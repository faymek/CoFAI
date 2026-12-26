"""PQFCv2 codec, release plans and opt-in full CTC regression."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cofai.engine.bitrate import bits_from_coded_unit
from cofai.engine.registry import instantiate_class
from cofai.latent_codecs.pqfcv2 import Pqfcv2Stage2Codec
from cofai.utils.download import parse_manifest


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/pqfcv2"
CODEC = "cofai.latent_codecs.pqfcv2.Pqfcv2Stage2Codec"
DINO_N = [20, 48, 72, 96, 120, 144, 192, 240]
QWEN_N = [48, 72, 120, 192, 240]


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


def _references():
    with (EXAMPLE / "reference_results.csv").open() as f:
        return list(csv.DictReader(f))


def test_release_coverage():
    entries = parse_manifest(EXAMPLE / "pqfcv2.manifest.txt")
    assert len(entries) == 21
    assert all(e.algo == "sha256" and len(e.value) == 64 for e in entries)
    paths, points = set(), set()
    plans = list((EXAMPLE / "plan").glob("*/*.yaml"))
    assert len(plans) == 6
    for path in plans:
        plan = yaml.safe_load(path.read_text())
        assert plan["name"] == path.stem and plan["args"]["real"]
        prefix = "qwen" if path.parent.name == "qwen3vl" else "dino"
        key = prefix + "_codec"
        codec = plan["model"][key]
        slot = plan["model"][prefix + "_backbone"]["slot"]
        assert codec["type"] == CODEC and codec["slot"] == slot
        rates = QWEN_N if slot == 9 else DINO_N
        assert list(plan["multi_run"]) == list(range(1, len(rates) + 1))
        for q, n in enumerate(rates, 1):
            weight = plan["multi_run"][q]["model"][key]["weights_path"]
            assert weight == f"${{PROJECT_ROOT}}/weights/pqfcv2/{path.parent.name}/blk{slot-1:02}/N{n:03}.npz"
            if q == 1:
                assert weight == codec["weights_path"]
            paths.add(weight)
            points.add((path.stem, q, n))
    assert paths == {f"${{PROJECT_ROOT}}/{e.dest}" for e in entries}
    rows = _references()
    assert len(points) == len(rows) == 45
    assert points == {(r["plan"], int(r["quality"]), int(r["n"])) for r in rows}


@pytest.mark.skipif(not os.getenv("PQFCV2_RESULTS"), reason="requires completed real-bitstream CTC results")
@pytest.mark.parametrize("row", _references(), ids=lambda r: f"{r['plan']}-q{r['quality']}")
def test_reference_result(row):
    folder = Path(os.environ["PQFCV2_RESULTS"]) / row["plan"] / f"q{row['quality']}"
    payload = json.loads((folder / "result.json").read_text())
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    assert cfg["args"]["real"] and cfg["args"]["max_samples"] is None
    codec = cfg["model"].get("dino_codec", cfg["model"].get("qwen_codec"))
    assert codec["type"] == CODEC
    assert Path(codec["weights_path"]).name == f"N{int(row['n']):03}.npz"
    assert payload["name"] == row["plan"] and payload["quality"] == row["quality"]
    assert len({r["file"] for r in payload["records"]}) == len(payload["records"]) == int(row["samples"])
    key, scale = {
        "mIoU (%)": ("semseg_mIoU", 100),
        "RMSE (m)": ("depth_rmse", 1),
        "AP (%)": ("det_AP", 100),
        "Accuracy (%)": ("vqa_accuracy", 1),
    }[row["metric"]]
    results = payload["results"]
    # Local regression limits: half a unit at four decimals (rates and RMSE)
    # or two decimals (percentage points). Preserve full precision in the CSV.
    for rate in ("bpp", "bpfp"):
        assert results[rate] == pytest.approx(float(row[rate]), abs=5e-5)
    tolerance = 5e-5 if key == "depth_rmse" else 0.005
    assert results[key] * scale == pytest.approx(float(row["value"]), abs=tolerance)
