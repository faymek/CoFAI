"""Return success only for a complete full-dataset CTC result."""
import json
import math
import sys
from pathlib import Path


def is_complete(path: Path, task: str) -> bool:
    try:
        data = json.loads(path.read_text())
        task_config = {
            "ade": (2000, ("bpp", "bpfp", "semseg_mIoU")),
            "nyu": (654, ("bpp", "bpfp", "depth_rmse", "depth_a1")),
            "det": (1000, ("bpp", "bpfp", "det_AP", "det_AP50")),
        }
        sample_count, metric_names = task_config[task]
        metrics = data["results"]
        return (len(data["records"]) == sample_count and
                all(isinstance(metrics[k], (float, int)) and math.isfinite(metrics[k])
                    for k in metric_names))
    except (OSError, ValueError, TypeError, KeyError):
        return False


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("ade", "nyu", "det"):
        raise SystemExit("usage: result_complete.py result.json ade|nyu|det")
    raise SystemExit(0 if is_complete(Path(sys.argv[1]), sys.argv[2]) else 1)
