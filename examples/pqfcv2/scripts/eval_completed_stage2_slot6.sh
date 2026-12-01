#!/usr/bin/env bash
# Evaluate 8-epoch stage-2 models on GPU 4-7, optionally waiting for trainers.
set -euo pipefail
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SOURCE_ROOT}"
[[ "$PROJECT_ROOT" = /* ]] || PROJECT_ROOT="$SOURCE_ROOT/$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/logs/pqfcv2/stage2_slot6_20k/eval_completed}"
STAGE1="$PROJECT_ROOT/weights/pqfcv2/dinov3/stage1_K256_e32_postln_l10_lr1e-3_slot6/stage1_K256_e32.npz"
VALIDATOR="$SOURCE_ROOT/examples/orfc_2446/dinov3/scripts/result_complete.py"
AUDITOR="$SOURCE_ROOT/examples/pqfcv2/audit_stage2_slot6.py"
export PROJECT_ROOT PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$OUTPUT_ROOT/driver"
exec 9>"$OUTPUT_ROOT/.eval.lock"
flock -n 9 || { echo 'Another evaluation pipeline already holds the lock.' >&2; exit 1; }

run_point() {
  local gpu="$1" n="$2" train_pid="${3:-}" task cfg result ckpt command used
  ckpt="$PROJECT_ROOT/weights/pqfcv2/dinov3/stage2_slot6_20k/N${n}_L10/best.pt"
  if [[ -n "$train_pid" ]]; then
    echo "[wait] N=$n trainer_pid=$train_pid"
    while kill -0 "$train_pid" 2>/dev/null; do
      command="$(tr '\0' ' ' <"/proc/$train_pid/cmdline" 2>/dev/null || true)"
      if [[ "$command" != *"stage2_slot6.py train"* || "$command" != *"--latent-tokens $n"* ]]; then break; fi
      sleep 30
    done
    echo "[trainer-exited] N=$n pid=$train_pid $(date -Is)"
  fi
  "$PYTHON_BIN" -u "$AUDITOR" --project-root "$PROJECT_ROOT" --n "$n" \
    --output "$OUTPUT_ROOT/N${n}/checkpoint_audit.json"
  while true; do
    used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 2048 )); then break; fi
    echo "[wait-gpu] N=$n GPU=$gpu memory_used_mib=$used"
    sleep 30
  done
  for task in ade nyu det; do
    case "$task" in
      ade) cfg=ade20k-val__dinov3-vitl16-slot6__PQFCv2-stage2__semseg ;;
      nyu) cfg=nyuv2-val__dinov3-vitl16-slot6__PQFCv2-stage2__depth ;;
      det) cfg=coco-val1k__dinov3-vitl16-slot6__PQFCv2-stage2__det ;;
    esac
    result="$OUTPUT_ROOT/N${n}/$cfg/result.json"
    if "$PYTHON_BIN" "$VALIDATOR" "$result" "$task"; then
      echo "[skip] N=$n task=$task: full result already exists"
      continue
    fi
    echo "[start] GPU=$gpu N=$n task=$task $(date -Is)"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u -m cofai.engine.run_eval \
      --config-dir="$SOURCE_ROOT/examples/pqfcv2/plan" --config-name="$cfg" \
      "model.dino_codec.stage1_path=$STAGE1" "model.dino_codec.checkpoint_path=$ckpt" \
      "args.output_dir=$OUTPUT_ROOT/N${n}" args.real=true args.multi_run=false \
      >"$OUTPUT_ROOT/driver/N${n}_${task}.log" 2>&1
    "$PYTHON_BIN" "$VALIDATOR" "$result" "$task"
    if [[ "$task" == nyu ]]; then
      "$PYTHON_BIN" - "$result" <<'PY'
import json, math, sys
value = json.load(open(sys.argv[1]))['results']['depth_abs_rel']
if not isinstance(value, (int, float)) or not math.isfinite(value):
    raise ValueError('invalid NYU AbsRel')
PY
    fi
    echo "[done] GPU=$gpu N=$n task=$task $(date -Is)"
  done
}

read -r -a points <<< "${POINTS:-20 48 72 96}"
read -r -a gpus <<< "${GPUS:-4 5 6 7}"
read -r -a train_pids <<< "${TRAIN_PIDS:-}"
if (( ${#points[@]} != ${#gpus[@]} )); then echo 'POINTS and GPUS must have the same length' >&2; exit 1; fi
if (( ${#train_pids[@]} != 0 && ${#train_pids[@]} != ${#points[@]} )); then echo 'TRAIN_PIDS must match POINTS' >&2; exit 1; fi
pids=()
for i in "${!points[@]}"; do
  run_point "${gpus[$i]}" "${points[$i]}" "${train_pids[$i]:-}" & pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then echo "At least one evaluation failed; inspect $OUTPUT_ROOT/driver" >&2; exit "$status"; fi
echo "All full-dataset evaluations completed for N=${points[*]}."
