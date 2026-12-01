#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
gpu=${1:?GPU ID required}
root="$ORFC_SOURCE_ROOT"
project="$PROJECT_ROOT"
out="$project/logs/orfc_2446/dinov3_blk23_cached_rate"
export PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
case "$gpu" in
  0) specs=(16:32 64:8) ;;
  1) specs=(256:32 256:8) ;;
  2) specs=(1024:32 1024:16) ;;
  3) specs=(512:16 512:8) ;;
  *) echo 'GPU must be 0–3' >&2; exit 2 ;;
esac
mkdir -p "$out/driver"
cd "$root"
for spec in "${specs[@]}"; do
  K=${spec%:*}; e=${spec#*:}
  for task in ade nyu; do
    dest="$out/${task}_K${K}_e${e}.json"
    if [[ -f "$dest" ]] && "$PYTHON_BIN" - "$dest" "$task" <<'PY'
import json,sys
try:
    d=json.load(open(sys.argv[1])); n=2000 if sys.argv[2]=='ade' else 654
    ok=d['sample_count']==n and len(d['records'])==n
except (OSError,ValueError,KeyError):ok=False
raise SystemExit(0 if ok else 1)
PY
    then
      echo "[skip] $dest is complete"
      continue
    fi
    echo "[start] $task K${K}e${e} $(date -Is)"
    "$PYTHON_BIN" -u examples/orfc_2446/dinov3/scripts/recompute_blk23_rate_from_cached_features.py \
      --task "$task" --K "$K" --embedding-dim "$e"
    echo "[done] $task K${K}e${e} $(date -Is)"
  done
done
