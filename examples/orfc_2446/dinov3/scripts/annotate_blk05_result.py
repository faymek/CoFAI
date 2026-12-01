"""Correct a release plan's training-domain label and preserve its source."""
import argparse
import json
import os
from pathlib import Path
import tempfile


def annotate(result_dir, artifact):
    result_path = result_dir / "result.json"
    data = json.loads(result_path.read_text())
    description = "ImageNet5k-trained DINOv3 blk05 ORFC with original ECVQ assignment"
    if data.get("description") != description:
        data["release_plan_original_description"] = data.get("description")
    data["description"] = description
    data["artifact_path"] = str(artifact)
    data["training_domain"] = "ImageNet5k"
    with tempfile.NamedTemporaryFile(mode="w", dir=result_dir, delete=False) as f:
        temporary = f.name
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(temporary, result_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result_dir", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--all", action="store_true", help="Annotate completed runs under result_dir; artifact is their directory")
    args = p.parse_args()
    if args.all:
        for path in sorted(args.result_dir.glob("*/result.json")):
            if not path.parent.name.startswith(("ade_", "nyu_")):
                continue
            artifact = args.artifact / (path.parent.name.split("_", 1)[1] + ".npz")
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
            annotate(path.parent, artifact)
        print(f"Annotated completed results under {args.result_dir}")
    else:
        annotate(args.result_dir, args.artifact)


if __name__ == "__main__":
    main()
