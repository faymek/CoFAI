#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON_BIN:-python}" -u "$ROOT/examples/pqfcv2/train_tokenpq_stage1.py" \
 --rms-source "${RMS_SOURCE:?Set RMS_SOURCE}" \
 --backbone "${BACKBONE:?Set BACKBONE}" \
 --feature-index "${ADE_INDEX:?Set ADE_INDEX}" \
 --feature-index "${NYU_INDEX:?Set NYU_INDEX}" \
 --output-dir "${OUTPUT_DIR:-$ROOT/weights/tokenpq/dinov3/stage1_K2048_e8}" "$@"
