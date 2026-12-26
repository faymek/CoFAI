"""Pack measured codec weights and run their native CoFAI CTC plans."""

import hashlib
import os
import shlex
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.ctc.rd.reproduce import HERE, REPO, check, points


METHODS = {"2446": "M2446_ORFC", "2507": "M2507_VQ-UFC", "2572": "M2572_PQFCv2"}
CURVES = {"M2446": "2446", "M2507-ADE": "2507", "M2507-NYU": "2507", "Proposed": "2572", "Bypass": "bypass"}


def select(rows, method, task, block):
    tasks = {"both": {"semseg", "depth"}, "all": {"semseg", "depth", "det", "vqa"}}
    selected = [
        row for row in rows
        if (method == "all" or CURVES[row["curve"]] == method)
        and Path(row["plan"]).stem.split("__")[-1] in tasks.get(task, {task})
        and (block == "all" or row["figure"].split("_")[-2] == block)
    ]
    if not selected:
        raise ValueError(f"No plans matched METHOD={method} TASK={task} BLOCK={block}")
    return selected


def hashes():
    from cofai.utils.download import parse_manifest

    return {str(e.dest): e.value for e in parse_manifest(HERE / "weights.manifest.txt")}


def unpack(archive, rows, root):
    """Install only listed weights, preserving existing files and repository YAMLs."""
    expected = hashes()
    with zipfile.ZipFile(archive) as z:
        for row in {r["weight"]: r for r in rows if r["weight"]}.values():
            name = row["weight"]
            target = root / name
            method = METHODS[CURVES[row["curve"]]]
            member = name if name in z.NameToInfo else f"{method}/{name}"
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != expected[name]:
                raise ValueError(f"Checksum mismatch in {archive}: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with target.open("xb") as f:
                    f.write(data)


def pack(rows, root, out):
    """Build one ZIP per method and one grouped ZIP using the same YAML paths."""
    expected = hashes()
    if {r["weight"] for r in rows if r["weight"]} != set(expected):
        raise ValueError("Release table and manifest disagree")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out / "CoFAI-RD-M2446-M2507-M2572.zip", "w", zipfile.ZIP_DEFLATED) as combined:
        for code, label in METHODS.items():
            chosen = select(rows, code, "all", "all")
            files = sorted({r["weight"] for r in chosen})
            plans = sorted({r["plan"] for r in chosen})
            manifest = "".join(f"{name}  sha256:{expected[name]}\n" for name in files)
            with zipfile.ZipFile(out / f"{label}.zip", "w", zipfile.ZIP_DEFLATED) as single:
                for name in files:
                    data = (root / name).read_bytes()
                    if hashlib.sha256(data).hexdigest() != expected[name]:
                        raise ValueError(f"Checksum mismatch: {name}")
                    single.writestr(name, data)
                    combined.writestr(f"{label}/{name}", data)
                for name in plans:
                    combined.write(REPO / name, f"{label}/{name}")
                combined.writestr(f"{label}/weights.manifest.txt", manifest)
            print(f"{label}: {len(files)} weights, {len(plans)} plans, {len(chosen)} operating points")
        combined.write(HERE / "weights.manifest.txt", "weights.manifest.txt")
        combined.write(HERE / "points.csv", "points.csv")
        combined.write(HERE / "README.md", "README.md")
        for name in sorted({r["plan"] for r in rows if not r["weight"]}):
            combined.write(REPO / name, name)


def evaluate(rows, root, out):
    dry = os.getenv("DRY_RUN") == "1"
    devices = os.getenv("GPU_IDS", os.getenv("GPUS", "0")).split(",")
    if not all(d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        raise ValueError("GPU_IDS must be a comma-separated list of distinct GPU numbers")
    plans = sorted({r["plan"] for r in rows})
    print(f"SOURCE_ROOT={REPO}\nPROJECT_ROOT={root}\nOUTPUT_DIR={out}")
    if not dry:
        check(rows, root)
        (out / "runner_logs").mkdir(parents=True, exist_ok=True)

    def worker(gpu, assigned):
        for name in assigned:
            plan = REPO / name
            bypass = "__Bypass__" in plan.name
            coding = str(not bypass).lower()
            cmd = [sys.executable, "-m", "cofai.engine.run_eval", str(plan),
                   f"args.multi_run={coding}", "args.cuda=true", f"args.real={coding}", f"args.output_dir={out}"]
            if "mmstar" in plan.name and bypass:
                cmd += ["+model.qwen_backbone.patch_channels_last=true"]
                if os.getenv("QWEN_MODEL_PATH"):
                    cmd += ["model.qwen_backbone.model_path=" + os.environ["QWEN_MODEL_PATH"]]
            sys.stdout.write(f"CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}\n")
            if dry:
                continue
            log = out / "runner_logs" / f"{plan.stem}.log"
            with log.open("w") as f:
                job = subprocess.run(cmd, cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                     stdout=f, stderr=subprocess.STDOUT)
            if job.returncode:
                raise RuntimeError(f"Failed {name}, see {log}")

    with ThreadPoolExecutor(max_workers=1 if dry else len(devices)) as pool:
        futures = [pool.submit(worker, gpu, plans[i::len(devices)]) for i, gpu in enumerate(devices)]
        for job in futures:
            job.result()
    print(f"Selected {len(plans)} plans and {len(rows)} operating points")


def main():
    root = Path(os.environ.get("PROJECT_ROOT", REPO)).resolve()
    action = sys.argv[1]
    rows = points()
    if action == "pack":
        check(rows, root)
        pack(rows, root, Path(os.environ.get("RELEASE_DIR", root / "weights/ctc-rd-release")))
        return
    rows = select(rows, os.getenv("METHOD", "all"), os.getenv("TASK", "all"), os.getenv("BLOCK", "all"))
    if action == "prepare":
        if os.getenv("ARCHIVE"):
            unpack(Path(os.environ["ARCHIVE"]), rows, root)
        check(rows, root)
    elif action == "eval":
        evaluate(rows, root, Path(os.getenv("OUTPUT_DIR", REPO / "logs/ctc_rd_native")).resolve())
    else:
        raise ValueError("Expected prepare, eval or pack")


if __name__ == "__main__":
    main()
