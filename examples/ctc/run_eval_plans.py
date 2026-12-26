"""Run native CoFAI multi_run plans, with a fresh CUDA process per MMStar rate."""

import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def evaluate(plan, gpu, output):
    def command(path):
        return [sys.executable, "-m", "cofai.engine.run_eval", str(path), "args.multi_run=true",
                "args.cuda=true", "args.real=true", f"args.output_dir={output}"]

    cmd = command(plan)
    sys.stdout.write(f"CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}\n")
    if os.getenv("DRY_RUN") == "1":
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    folder = output / plan.stem
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "eval.log").open("w") as log:
        if not plan.name.endswith("__vqa.yaml"):
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            return

        # Limit each native multi_run to one rate so the VLM is released on exit.
        cfg = yaml.safe_load(plan.read_text())
        rates = cfg.pop("multi_run")
        summaries = []
        with TemporaryDirectory() as tmp:
            single = Path(tmp) / plan.name
            cmd = command(single)
            for quality, patch in rates.items():
                single.write_text(yaml.safe_dump(dict(cfg, multi_run={quality: patch}), sort_keys=False))
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                summaries.append(json.loads((folder / "summary.json").read_text()))
        # Match the engine's summary layout, including missing per-category metrics.
        keys = sorted({k for s in summaries for k in s["results"]})
        summary = dict(summaries[0], qualities=list(map(str, rates)))
        summary["results"] = {k: [s["results"].get(k, [None])[0] for s in summaries] for k in keys}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    devices = os.getenv("GPU_IDS", os.getenv("GPUS", "0")).split(",")
    if not all(g.isdigit() for g in devices) or len(set(devices)) != len(devices):
        raise SystemExit("GPU_IDS must list distinct GPU numbers")
    task = os.getenv("TASK", "all")
    tasks = {"all": ["semseg", "depth", "det", "vqa"], "both": ["semseg", "depth"]}.get(task, [task])
    block = os.getenv("BLOCK", "all")
    slots = {"blk05": "slot6", "blk23": "slot24", "blk08": "slot9"}
    plans = []
    for path in map(Path, sys.argv[1:]):
        _, model, _, task_name = path.stem.split("__")
        if task_name in tasks and (block == "all" or slots.get(block) == model.split("-")[-1]):
            plans.append(path)
    if not plans or not all(p.is_file() for p in plans):
        raise SystemExit("No matching CTC plans or missing plan file")
    output = Path(os.getenv("OUTPUT_DIR", "logs")).resolve()

    def worker(gpu, group):
        for plan in group:
            evaluate(plan, gpu, output)

    # Keep the command preview ordered even with unbuffered stdout.
    workers = 1 if os.getenv("DRY_RUN") == "1" else len(devices)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(worker, gpu, plans[i::len(devices)]) for i, gpu in enumerate(devices)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
