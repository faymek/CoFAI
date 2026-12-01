#!/usr/bin/env bash
# Re-extract the original ADE/NYU PQFCv2 mix at DINOv3 slot 6.
set -euo pipefail
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SOURCE_ROOT}"
[[ "$PROJECT_ROOT" = /* ]] || PROJECT_ROOT="$SOURCE_ROOT/$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
FEATURE_ROOT="${FEATURE_ROOT:-$PROJECT_ROOT/features/pqfcv2/dinov3_slot6}"
LOG_DIR="${LOG_DIR:-$PROJECT_ROOT/logs/pqfcv2/extract_slot6_20k}"
export PROJECT_ROOT PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$LOG_DIR" "$FEATURE_ROOT/ade" "$FEATURE_ROOT/nyu"
read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
PIDS=()
for index in "${!GPUS[@]}"; do
  gpu="${GPUS[$index]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u "$SOURCE_ROOT/examples/pqfcv2/extract_features.py" \
    --project-root "$PROJECT_ROOT" \
    --ade-list "$SOURCE_ROOT/examples/vq_ufc/dinov3/data_lists/ade_1w.txt" \
    --nyu-list "$SOURCE_ROOT/examples/vq_ufc/dinov3/data_lists/nyu_train_1w.txt" \
    --ade-root "$PROJECT_ROOT/data/ADEChallengeData2016/images/training" \
    --nyu-root "$PROJECT_ROOT/data/NYU" \
    --ade-out "$FEATURE_ROOT/ade" --nyu-out "$FEATURE_ROOT/nyu" \
    --slot 6 --num-shards "${#GPUS[@]}" --shard-index "$index" --device cuda:0 \
    --max-batch-tokens "${MAX_BATCH_TOKENS:-4096}" >"$LOG_DIR/gpu${gpu}.log" 2>&1 &
  PIDS+=("$!")
done
status=0
for pid in "${PIDS[@]}"; do wait "$pid" || status=1; done
if (( status )); then echo "Extraction failed; inspect $LOG_DIR" >&2; exit "$status"; fi
echo "Extraction completed: $FEATURE_ROOT"
