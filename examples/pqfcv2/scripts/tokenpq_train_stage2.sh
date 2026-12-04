#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
N="${1:?usage: train_stage2.sh N [extra args]}";shift
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON_BIN:-python}" -u "$ROOT/examples/pqfcv2/train_tokenpq_stage2.py" \
 --stage1 "${STAGE1:-$ROOT/weights/tokenpq/dinov3/TokenPQ_stage1_K2048_e8.npz}" \
 --backbone "${BACKBONE:?Set BACKBONE}" \
 --feature-index "${ADE_INDEX:?Set ADE_INDEX}" \
 --feature-index "${NYU_INDEX:?Set NYU_INDEX}" \
 --output-dir "${OUTPUT_DIR:-$ROOT/weights/tokenpq/dinov3/stage2_N$N}" --latent-tokens "$N" "$@"
