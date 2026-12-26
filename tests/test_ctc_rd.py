"""The release covers every historical point, including both M2507 domains."""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from cofai.utils.download import parse_manifest
from examples.ctc.rd import reproduce as rd


def test_rd_plans_cover_every_panel(tmp_path):
    rows = rd.points()
    assert {r["figure"] for r in rows} == set(rd.PANELS)
    assert len({(r["plan"], r["quality"]) for r in rows}) == len(rows) == 158
    for panel in rd.PANELS:
        counts = Counter(r["curve"] for r in rows if r["figure"] == panel)
        expected = (4, 5, 5, 8, 1)
        if "blk23" in panel:
            expected = (8, 8, 8, 8, 1)
        elif "mmstar" in panel:
            expected = (7, 5, 5, 5, 1)
        assert counts == dict(zip(rd.CURVES, expected))
    for row in rows:
        cfg = rd.config(row, tmp_path)
        qwen = "mmstar" in row["figure"]
        backbone = cfg.model.qwen_backbone if qwen else cfg.model.dino_backbone
        assert backbone.slot == (9 if qwen else 24 if "blk23" in row["figure"] else 6)
        if qwen:
            assert backbone.patch_channels_last and not backbone.do_sample
            assert backbone.max_new_tokens == 512
        if row["curve"].startswith("M2507"):
            assert row["quality"].startswith("S" if row["curve"] == "M2507-ADE" else "T")
        assert not cfg.args.multi_run and cfg.args.max_samples is None
    plans = {rd.REPO / r["plan"] for r in rows}
    assert len(plans) == 24
    for path in plans:
        expected = {str(q) for q in rd.plan(path).get("multi_run", {0: {}})}
        assert expected == {r["quality"] for r in rows if r["plan"] == str(path.relative_to(rd.REPO))}


def test_rd_manifest_matches_releases():
    rows = rd.points()
    entries = parse_manifest(rd.HERE / "weights.manifest.txt")
    manifest = {str(e.dest): e.value for e in entries}
    assert len(entries) == len(manifest) == 76
    assert manifest.keys() == {r["weight"] for r in rows if r["weight"]}
    assert all(e.algo == "sha256" and len(e.value) == 64 for e in entries)
    by_rate = {(Path(r["plan"]).stem, r["quality"]): r for r in rows}
    for folder in ("pqfcv2", "orfc_2446/shallow", "vq_ufc/shallow"):
        root = rd.REPO / "examples" / folder
        for e in parse_manifest(next(root.glob("*.manifest.txt"))):
            assert manifest[str(e.dest)] == e.value
        with (root / "reference_results.csv").open() as f:
            for ref in csv.DictReader(f):
                row = by_rate[ref["plan"], ref["quality"]]
                assert row["metric"] == ref["metric"]
                for k in ("samples", "bpp", "bpfp", "value"):
                    assert float(row[k]) == pytest.approx(float(ref[k]), rel=0, abs=1e-9)


def test_rd_report_rejects_wrong_point_or_partial_results(tmp_path):
    row = rd.points()[0]
    cfg = rd.config(row, tmp_path)
    OmegaConf.save(cfg, tmp_path / "config.yaml", resolve=True)
    result = {"name": cfg.name, "records": [{"file": "a"}],
              "results": {"bpp": 0.3, "bpfp": 0.08, "semseg_mIoU": 0.52}}
    (tmp_path / "result.json").write_text(json.dumps(result))
    assert rd.read_result(row, tmp_path, tmp_path, 1)["value"] == 52
    with pytest.raises(ValueError, match="sample count"):
        rd.read_result(row, tmp_path, tmp_path)
    cfg.model.dino_codec.ecvq = False
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="Changed model"):
        rd.read_result(row, tmp_path, tmp_path, 1)


def test_mmstar_historical_generation_ranges():
    from examples.ctc.rd.decoding import use_lookup

    for q in ("S04_N192", "S05_N240", "T02_N72"):
        assert all(use_lookup(q, i) for i in range(1500))
    assert [i for i in range(1500) if use_lookup("T01_N48", i)] == [
        *range(300, 750), *range(1200, 1500)
    ]
    for q in ("S01_N48", "T05_N240", "1", "0"):
        assert not any(use_lookup(q, i) for i in range(1500))


@pytest.mark.parametrize("method,code,rates", [("orfc_2446", "2446", 35), ("vq_ufc", "2507", 72), ("pqfcv2", "2572", 45)])
def test_rd_native_dry_run(method, code, rates, tmp_path):
    import os
    import subprocess
    import sys

    script = rd.REPO / "examples" / method / "scripts/run_eval_ctc.sh"
    result = subprocess.run(
        ["bash", str(script)], check=True, capture_output=True, text=True, cwd=tmp_path,
        env=dict(os.environ, PROJECT_ROOT=str(tmp_path), PYTHON_BIN=sys.executable, GPU_IDS="0,1",
                 DRY_RUN="1", TASK="all", BLOCK="all", OUTPUT_DIR=str(tmp_path / "out")),
    )
    calls = [s for s in result.stdout.splitlines() if s.startswith("CUDA_VISIBLE_DEVICES=")]
    assert len(calls) == 6
    assert f"6 plans and {rates} operating points" in result.stdout
    assert not (tmp_path / "out").exists()
    for call in calls:
        assert f"/examples/{method}/" in call and "-m cofai.engine.run_eval" in call
        assert "args.multi_run=true" in call and "args.real=true" in call
        assert "_path=" not in call
    from examples.ctc.rd.release import select

    selected = select(rd.points(), code, "both", "blk23")
    assert len(selected) == (32 if code == "2507" else 16)


def test_rd_archive_unpacks_only_verified_yaml_paths(tmp_path, monkeypatch):
    import hashlib
    import zipfile

    from examples.ctc.rd import release

    row = rd.points()[0]
    name = row["weight"]
    archive = tmp_path / "bundle.zip"
    monkeypatch.setattr(release, "hashes", lambda: {name: hashlib.sha256(b"weights").hexdigest()})
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(f"M2446_ORFC/{name}", b"weights")
        z.writestr("other.yaml", b"ignored")
    release.unpack(archive, [row], tmp_path)
    assert (tmp_path / name).read_bytes() == b"weights"
    assert not (tmp_path / "other.yaml").exists()
    (tmp_path / name).write_bytes(b"existing")
    release.unpack(archive, [row], tmp_path)
    assert (tmp_path / name).read_bytes() == b"existing"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"wrong")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        release.unpack(archive, [row], tmp_path)
