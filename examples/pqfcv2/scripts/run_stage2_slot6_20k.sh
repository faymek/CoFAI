#!/usr/bin/env bash
# Prepare shared teacher outputs, benchmark, then train eight N points on GPU 0-3.
set -euo pipefail
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SOURCE_ROOT}"
[[ "$PROJECT_ROOT" = /* ]] || PROJECT_ROOT="$SOURCE_ROOT/$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs/pqfcv2/stage2_slot6_20k}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/weights/pqfcv2/dinov3/stage2_slot6_20k}"
TRAINER="$SOURCE_ROOT/examples/pqfcv2/stage2_slot6.py"
export PROJECT_ROOT PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$LOG_DIR" "$OUTPUT_ROOT"
if [[ -n "${EXTRACTION_PID:-}" ]]; then
  while kill -0 "$EXTRACTION_PID" 2>/dev/null; do sleep 15; done
  if ! rg -q 'Extraction completed:' "$PROJECT_ROOT/logs/pqfcv2/extract_slot6_20k/launcher.log"; then
    echo 'Extraction did not finish successfully; refusing to start teacher cache.' >&2; exit 1
  fi
fi
"$PYTHON_BIN" -u "$TRAINER" prepare
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u "$TRAINER" cache --shard "$gpu" --shards 4 \
    --batch-size "${CACHE_BATCH_SIZE:-16}" --max-batch-tokens "${CACHE_MAX_TOKENS:-16000}" \
    >"$LOG_DIR/teacher_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then echo "Teacher cache failed; inspect $LOG_DIR" >&2; exit "$status"; fi
"$PYTHON_BIN" -u "$TRAINER" finalize
for n in 72 240; do
  CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" -u "$TRAINER" probe --latent-tokens "$n" \
    --output-dir "$OUTPUT_ROOT/probe_N$n" --lmbda "${LAMBDA:-10}" >"$LOG_DIR/probe_N$n.log" 2>&1
done
run_pair() {
  local gpu="$1" first="$2" second="$3" n dir resume
  for n in "$first" "$second"; do
    dir="$OUTPUT_ROOT/N${n}_L${LAMBDA:-10}"
    resume=()
    if [[ -f "$dir/last.pt" ]]; then resume=(--resume); fi
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u "$TRAINER" train --latent-tokens "$n" \
      --output-dir "$dir" --batch-size "${BATCH_SIZE:-16}" --max-batch-tokens "${MAX_BATCH_TOKENS:-16000}" \
      --lmbda "${LAMBDA:-10}" "${resume[@]}" >"$LOG_DIR/N${n}.log" 2>&1
  done
}
pids=()
run_pair 0 20 120 & pids+=("$!")
run_pair 1 48 144 & pids+=("$!")
run_pair 2 72 192 & pids+=("$!")
run_pair 3 96 240 & pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then echo "At least one training queue failed; inspect $LOG_DIR" >&2; exit "$status"; fi
echo 'All eight Stage 2 training runs completed.'
