"""Reproduce the six CTC rate–distortion panels from the released codec weights."""

import argparse
import csv
import json
import math
import multiprocessing
import os
import sys
from functools import lru_cache
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

METRICS = {
    "mIoU (%)": ("semseg_mIoU", 100),
    "RMSE (m)": ("depth_rmse", 1),
    "AP (%)": ("det_AP", 100),
    "Accuracy (%)": ("vqa_accuracy", 1),
}
CURVES = ("M2446", "M2507-ADE", "M2507-NYU", "Proposed", "Bypass")
PANELS = {
    "dinov3_blk05_semseg": "DINOv3 ViT-L/16 blk05 · ADE20K segmentation",
    "dinov3_blk05_depth": "DINOv3 ViT-L/16 blk05 · NYUv2 depth estimation",
    "dinov3_blk05_det": "DINOv3 ViT-L/16 blk05 · COCO object detection",
    "qwen3vl_8b_blk08_mmstar": "Qwen3-VL 8B (SigLIP2) blk08 · MMStar visual QA",
    "dinov3_blk23_semseg": "DINOv3 ViT-L/16 blk23 · ADE20K segmentation",
    "dinov3_blk23_depth": "DINOv3 ViT-L/16 blk23 · NYUv2 depth estimation",
}


def points():
    with (HERE / "points.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def plan(path):
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        return compose(config_name=path.stem, overrides=[f"hydra.searchpath=[file://{REPO}/conf]"])


def config(row, root):
    path = REPO / row["plan"]
    base = plan(path)
    q = row["quality"]
    q = int(q) if q.isdigit() else q
    cfg = base.copy()
    with open_dict(cfg):
        cfg.PROJECT_ROOT = str(root)
        rates = cfg.pop("multi_run", {})
    if row["weight"]:
        cfg = OmegaConf.merge(cfg, rates[q])
    cfg.args.quality = q
    cfg.args.multi_run = False
    cfg.args.device = "cuda"
    if "qwen_backbone" in cfg.model:
        backbone = cfg.model.qwen_backbone
        with open_dict(backbone):
            backbone.patch_channels_last = True
            if os.getenv("QWEN_MODEL_PATH"):
                backbone.model_path = os.environ["QWEN_MODEL_PATH"]
    OmegaConf.resolve(cfg)
    if cfg.name != path.stem or cfg.args.real != bool(row["weight"]):
        raise ValueError(f"Wrong plan or coding mode for {path} q{q}")
    codec = cfg.model.get("dino_codec") or cfg.model.qwen_codec
    if row["weight"] and str(root / row["weight"]) not in codec.values():
        raise ValueError(f"Unexpected weight for {path} q{q}")
    if not row["weight"] and not codec.type.endswith(".BypassLatentCodec"):
        raise ValueError(f"Expected bypass in {path}")
    return cfg


def check(rows, root):
    from cofai.utils.download import Status, parse_manifest, verify_file

    manifest = {str(e.dest): e for e in parse_manifest(HERE / "weights.manifest.txt")}
    files = {r["weight"] for r in rows if r["weight"]}
    for weight in sorted(files):
        status, detail = verify_file(root / weight, manifest[weight])
        if status != Status.OK:
            raise ValueError(f"{weight}: {detail}")
    inputs = set()
    models = set()
    for row in rows:
        cfg = config(row, root)
        ds = cfg.dataset
        if "qwen_backbone" in cfg.model:
            inputs.add(Path(ds.data_path))
            if os.getenv("QWEN_MODEL_PATH"):
                model = Path(cfg.model.qwen_backbone.model_path)
                if model in models:
                    continue
                models.add(model)
                inputs.add(model / "config.json")
                index = model / "model.safetensors.index.json"
                if index.exists():
                    inputs.update(model / f for f in json.loads(index.read_text())["weight_map"].values())
                else:
                    inputs.add(model / "model.safetensors")
        else:
            inputs.add(Path(cfg.model.dino_backbone.ckpt_path))
            inputs.update(Path(h.checkpoint) for h in cfg.model.heads.values())
            for key in ("img_path", "seg_map_path", "file_list", "split_file"):
                if ds.get(key):
                    inputs.add(Path(ds.root) / ds[key])
            for task in cfg.task_configs:
                if task.meter.get("ann_file"):
                    inputs.add(Path(task.meter.ann_file))
    missing = [str(p) for p in sorted(inputs) if not p.exists()]
    if missing:
        raise FileNotFoundError("\n".join(missing))
    if any("mmstar" in r["figure"] for r in rows) and not os.getenv("QWEN_MODEL_PATH"):
        print("QWEN_MODEL_PATH unset. The Hugging Face model will be resolved at runtime.")
    print(f"Checked {len(files)} weights, {len(set(r['plan'] for r in rows))} plans, {len(rows)} points.")


def folder(out, row):
    return out / Path(row["plan"]).stem / ("q" + row["quality"])


def evaluate(cfg, dest):
    from cofai.engine.run_eval import run_eval
    from cofai.engine.runtime import suppress_unnecessary_runtime_output

    suppress_unnecessary_runtime_output(verbose=bool(cfg.args.verbose))

    cfg.args.output_dir = str(dest.parent.parent)
    from examples.ctc.rd.decoding import historical_generation

    with historical_generation(cfg):
        run_eval(cfg, write_subdir=str(dest), result_quality=str(cfg.args.quality))


def read_result(row, dest, root, limit=None):
    cfg = config(row, root)
    saved = OmegaConf.load(dest / "config.yaml")
    payload = json.loads((dest / "result.json").read_text())
    records = payload["records"]
    expected = int(row["samples"])
    if limit:
        expected = min(expected, limit)
    if (payload["name"] != cfg.name or str(saved.args.quality) != row["quality"]
            or saved.args.real != cfg.args.real or len(records) != expected
            or len({r["file"] for r in records}) != expected):
        raise ValueError(f"Wrong plan, rate, mode or sample count in {dest}")
    # Earlier PQFCv2 runs set this memory format at load time, outside Hydra.
    if "qwen_backbone" in saved.model and "patch_channels_last" not in saved.model.qwen_backbone:
        with open_dict(cfg.model.qwen_backbone):
            cfg.model.qwen_backbone.pop("patch_channels_last")
    for key in ("model", "task_configs", "dataset", "test_transforms", "collate"):
        if saved.get(key) != cfg.get(key):
            raise ValueError(f"Changed {key} in {dest}")
    metrics = payload["results"]
    key, scale = METRICS[row["metric"]]
    values = dict(bpp=metrics["bpp"], bpfp=metrics["bpfp"], value=metrics[key] * scale)
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError(f"Non-finite result in {dest}")
    return values


def run(rows, root, out, limit):
    check(rows, root)
    for row in rows:
        dest = folder(out, row)
        if (dest / "result.json").exists():
            read_result(row, dest, root, limit)
            print(f"Verified existing {dest}")
            continue
        cfg = config(row, root)
        cfg.args.max_samples = limit
        if "qwen_backbone" in cfg.model:
            # Each rate releases its entire VLM and CUDA context before the next load.
            job = multiprocessing.get_context("spawn").Process(target=evaluate, args=(cfg, dest))
            job.start()
            job.join()
            if job.exitcode:
                raise RuntimeError(f"MMStar failed at {dest} with exit code {job.exitcode}")
        else:
            evaluate(cfg, dest)
        read_result(row, dest, root, limit)


def report(rows, root, out):
    measured = []
    for row in rows:
        dest = folder(out, row)
        # Native single-run Bypass plans write directly to the plan directory.
        if row["curve"] == "Bypass" and not (dest / "result.json").exists():
            dest = dest.parent
        actual = read_result(row, dest, root)
        delta = {"delta_" + k: v - float(row[k]) for k, v in actual.items()}
        measured.append({**row, **actual, **delta})
    with (out / "measured.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=measured[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(measured)
    plot(measured, out / "measured", "bpp", "value")


def plot(rows, dest, xkey, ykey):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    dest.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14,
        "axes.labelsize": 11, "axes.edgecolor": "#606060", "axes.linewidth": .75,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
        "legend.framealpha": .97, "legend.edgecolor": "#dddddd",
    })
    styles = [
        ("M2446", "#187a67", "s", "-"),
        ("M2507 (ADE)", "#c75313", "o", "-"),
        ("M2507 (NYU)", "#c75313", "^", (0, (5, 2.1))),
        ("Proposed", "#2166ac", "o", "-"),
    ]
    for panel, title in PANELS.items():
        data = [r for r in rows if r["figure"] == panel]
        fig, ax = plt.subplots(figsize=(7.0, 4.65), layout="constrained", facecolor="white")
        for curve, (label, color, marker, line) in zip(CURVES[:-1], styles, strict=True):
            pairs = sorted((float(r[xkey]), float(r[ykey])) for r in data if r["curve"] == curve)
            xs, ys = zip(*pairs)
            ax.plot(xs, ys, color=color, label=label, marker=marker, linestyle=line,
                    linewidth=1.65, markersize=4.1, markeredgewidth=.6, zorder=3)
        baseline, = [float(r[ykey]) for r in data if r["curve"] == "Bypass"]
        metric = data[0]["metric"]
        value = f"{baseline:.4f}" if metric == "RMSE (m)" else f"{baseline:.2f}%"
        ax.axhline(baseline, color="#686868", linewidth=1.15, linestyle=(0, (4.5, 3.0)),
                   label=f"Original features ({value})", zorder=2)
        ax.set_xlim(0, max(float(r[xkey]) for r in data) * 1.055)
        ax.margins(y=.09)
        ax.set_title(title, pad=10)
        ax.set_xlabel("BPP")
        ax.set_ylabel(metric)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=7, min_n_ticks=5))
        ax.tick_params(length=3.25, width=.65, color="#606060")
        loc = {"depth": "upper right", "mmstar": "center right"}.get(panel.split("_")[-1], "lower right")
        ax.legend(loc=loc, handlelength=2.45, borderpad=.7, labelspacing=.48)
        fig.savefig(dest / f"{panel}_rd.png", dpi=260, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "report", "reference"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--figure", choices=PANELS)
    parser.add_argument("--curve", choices=CURVES)
    parser.add_argument("--quality")
    parser.add_argument("--max-samples", type=int)
    args = parser.parse_args()
    root = Path(os.getenv("PROJECT_ROOT", REPO)).resolve()
    out = (args.out or root / "logs/ctc_rd").resolve()
    rows = points()
    if args.action in ("reference", "report") and any((args.figure, args.curve, args.quality)):
        parser.error("Reports require all curves and points")
    if args.max_samples is not None and (args.action != "run" or args.max_samples < 1):
        parser.error("--max-samples requires run and a positive count")
    for key in ("figure", "curve", "quality"):
        if getattr(args, key):
            rows = [r for r in rows if r[key] == getattr(args, key)]
    if not rows:
        parser.error("No matching operating point")
    if args.action == "check":
        check(rows, root)
    elif args.action == "run":
        if args.max_samples:
            out = out / f"smoke-{args.max_samples}"
        run(rows, root, out, args.max_samples)
    elif args.action == "report":
        report(rows, root, out)
    else:
        plot(rows, out / "reference", "plot_bpp", "plot_value")


if __name__ == "__main__":
    main()
