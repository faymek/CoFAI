"""Aggregate completed real-bitstream ADE/NYU/COCO evaluations."""
import argparse
import csv
import json
import os
import re
import tempfile
from pathlib import Path

from result_complete import is_complete


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result_dir", type=Path)
    args = p.parse_args()
    result_dir = args.result_dir
    pattern = re.compile(r"^(ade|nyu|det)_blk05_K(\d+)_emb(\d+)_.*?_lmbda([0-9.]+)_")
    rows = {}
    for result_path in sorted(result_dir.glob("*/result.json")):
        match = pattern.match(result_path.parent.name)
        if not match:
            continue
        task, K, e, rate_lambda = match.groups()
        if not is_complete(result_path, task):
            continue
        identity = result_path.parent.name[len(task) + 1:]
        item = rows.setdefault(identity, {"checkpoint": identity, "K": int(K),
                                          "e": int(e), "lambda": float(rate_lambda)})
        try:
            record = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            # Another worker may currently be writing its result.
            continue
        metrics = record["results"]
        item[f"{task}_bpp"] = metrics["bpp"]
        item[f"{task}_bpfp"] = metrics["bpfp"]
        item[f"{task}_samples"] = len(record.get("records", []))
        item[f"{task}_result"] = str(result_path)
        if task == "ade":
            item["ade_miou"] = metrics["semseg_mIoU"]
        elif task == "nyu":
            item["nyu_rmse"] = metrics["depth_rmse"]
            item["nyu_abs_rel"] = metrics["depth_abs_rel"]
            item["nyu_a1"] = metrics["depth_a1"]
        else:
            item["det_ap"] = metrics["det_AP"]
            item["det_ap50"] = metrics["det_AP50"]
    if not rows:
        raise FileNotFoundError(f"No completed ECVQ results in {result_dir}")
    data = sorted(rows.values(), key=lambda r: (1024 / r["e"] * (r["K"].bit_length()-1),
                                               r["K"], r["e"], r["lambda"]))
    fields = ["checkpoint", "K", "e", "lambda", "ade_bpp", "ade_miou", "ade_samples",
              "nyu_bpp", "nyu_rmse", "nyu_abs_rel", "nyu_a1", "nyu_samples", "ade_result", "nyu_result",
              "ade_bpfp", "nyu_bpfp", "det_bpfp", "det_bpp", "det_ap", "det_ap50", "det_samples", "det_result"]
    json_path, csv_path = result_dir / "summary.json", result_dir / "summary.csv"
    for dest, json_format in ((json_path, True), (csv_path, False)):
        with tempfile.NamedTemporaryFile(mode="w", dir=result_dir, delete=False, newline="") as f:
            temporary = f.name
            if json_format:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write("\n")
            else:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(data)
        os.replace(temporary, dest)
    print(f"Wrote {len(data)} configurations to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
