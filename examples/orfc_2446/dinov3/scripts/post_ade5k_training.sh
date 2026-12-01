#!/usr/bin/env bash
# Wait for a complete training run, then fit the train-only coding PMF and
# evaluate the best artifact on the three DINOv3 blk05 tasks.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
gpu=${1:?GPU ID required}
K=${2:?codebook K required}
case "$K" in 4) lmbda=0.5 ;; 8) lmbda=3 ;; 16) lmbda=5 ;; 256) lmbda=40 ;; *) exit 2 ;; esac
root="$ORFC_SOURCE_ROOT"
project="$PROJECT_ROOT"
feature_root="$ORFC_FEATURES_ROOT/dinov3_vitl16_ade/blk05"
work="$ORFC_FEATURES_ROOT/dinov3_vitl16_ade5k_orfc_slot6"
out="$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16_ade5k_slot6/K${K}_e32_l${lmbda}_reg2rest_postln_lr0.0003_s42"
results="$project/logs/orfc_2446/dinov3_ade5k_slot6/eval"
export PROJECT_ROOT="$project" PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$root"
while :; do
  all_done=1
  for spec in 0:4:0.5 1:8:3 2:16:5 3:256:40; do
    other_gpu=${spec%%:*}
    rest=${spec#*:}
    other_k=${rest%%:*}
    other_lambda=${rest#*:}
    other_out="$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16_ade5k_slot6/K${other_k}_e32_l${other_lambda}_reg2rest_postln_lr0.0003_s42"
    if [[ -f "$other_out/history.jsonl" ]] && "$PYTHON_BIN" - "$other_out/history.jsonl" <<'PY'
import json, sys
from pathlib import Path
try:
    lines = Path(sys.argv[1]).read_text().splitlines()
    complete = bool(lines) and json.loads(lines[-1])['epoch'] == 10
except (OSError, ValueError, KeyError):
    complete = False
raise SystemExit(0 if complete else 1)
PY
    then
      # History is flushed before the final checkpoint and export.
      if pgrep -f "[r]un_ade5k_training.sh ${other_gpu} ${other_k}" >/dev/null; then
        all_done=0
      elif [[ ! -s "$other_out/best.npz" || ! -s "$other_out/best.pt" ]]; then
        echo "Training ended without best artifacts: $other_out" >&2
        exit 1
      fi
    else
      all_done=0
      if ! pgrep -f "[r]un_ade5k_training.sh ${other_gpu} ${other_k}" >/dev/null; then
        echo "Training stopped before epoch 10: $other_out" >&2
        exit 1
      fi
    fi
  done
  if [[ $all_done == 1 ]]; then break; fi
  sleep 60
done
[[ -s "$out/best.npz" && -s "$out/best.pt" ]]
[[ -s "$work/train_list.txt" ]]
artifact="$out/best_train_pmf.npz"
if [[ -f "$artifact" ]] && "$PYTHON_BIN" - "$out/best.npz" "$artifact" "$work/train_list.txt" <<'PY'
import hashlib,sys
import numpy as np
from pathlib import Path
try:
    with np.load(sys.argv[1],allow_pickle=False) as best, np.load(sys.argv[2],allow_pickle=False) as fitted:
        valid = (str(fitted['pmf_source']) == 'training_histogram' and
                 int(fitted['pmf_training_images']) == 4950 and
                 str(fitted['pmf_file_list_sha256']) == hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest() and
                 all(np.array_equal(best[key],fitted[key]) for key in ('R','codebooks','assignment_log_prior','lmbda')))
except (OSError,ValueError,KeyError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
then
  echo "[skip] verified training PMF $artifact"
else
  cp "$out/best.npz" "$artifact"
  "$PYTHON_BIN" -u examples/orfc_2446/dinov3/offline/fit_entropy_pmf.py \
    "$artifact" "$feature_root" --file-list "$work/train_list.txt"
fi
mkdir -p "$results"
for task in ade nyu det; do
  case "$task" in
    ade) plan="$root/examples/orfc_2446/plan/dinov3/ade20k-val__dinov3-vitl16-slot6__ORFC__semseg.yaml" ;;
    nyu) plan="$root/examples/orfc_2446/plan/dinov3/nyuv2-val__dinov3-vitl16-slot6__ORFC__depth.yaml" ;;
    det) plan="$root/examples/orfc_2446/plan/dinov3/coco-val1k__dinov3-vitl16-slot6__ORFC__det.yaml" ;;
  esac
  name="${task}_K${K}_e32_l${lmbda}_reg2rest"
  if "$PYTHON_BIN" examples/orfc_2446/dinov3/scripts/result_complete.py "$results/$name/result.json" "$task"; then
    echo "[skip] $name complete"
    continue
  fi
  echo "[start] $name $(date -Is)"
  "$PYTHON_BIN" -u -m cofai.engine.run_eval "$plan" \
    "name=$name" args.real=true args.multi_run=false \
    'description=ADE5k trained DINOv3 blk05 ORFC with reg2 and remaining token statistics ECVQ' \
    "args.output_dir=$results" \
    model.dino_codec.type=examples.orfc_2446.ecvq_codec.ECVQOrthoRotationFeatureCodec \
    "model.dino_codec.orfc_weights_path=$artifact"
  "$PYTHON_BIN" examples/orfc_2446/dinov3/scripts/result_complete.py "$results/$name/result.json" "$task"
  "$PYTHON_BIN" examples/orfc_2446/dinov3/scripts/summarize_ade5k_reg2rest.py
  echo "[done] $name $(date -Is)"
done
