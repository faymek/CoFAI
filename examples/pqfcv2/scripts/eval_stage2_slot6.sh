#!/usr/bin/env bash
# CTC evaluation for a trained slot-6 adapter using real rANS streams.
set -euo pipefail
SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$SOURCE_ROOT}"
[[ "$PROJECT_ROOT" = /* ]] || PROJECT_ROOT="$SOURCE_ROOT/$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
N="${1:?usage: eval_stage2_slot6.sh N [Hydra overrides]}"; shift
STAGE1="${STAGE1:-$PROJECT_ROOT/weights/pqfcv2/dinov3/stage1_K256_e32_postln_l10_lr1e-3_slot6/stage1_K256_e32.npz}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/weights/pqfcv2/dinov3/stage2_slot6_20k/N${N}_L10/best.pt}"
OUTPUT="${EVAL_OUTPUT:-$PROJECT_ROOT/logs/pqfcv2/stage2_slot6_20k/eval_N${N}}"
export PROJECT_ROOT PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
for task in ade20k-val__dinov3-vitl16-slot6__PQFCv2-stage2__semseg nyuv2-val__dinov3-vitl16-slot6__PQFCv2-stage2__depth coco-val1k__dinov3-vitl16-slot6__PQFCv2-stage2__det; do
  "$PYTHON_BIN" -m cofai.engine.run_eval --config-dir="$SOURCE_ROOT/examples/pqfcv2/plan" \
    --config-name="$task" "model.dino_codec.stage1_path=$STAGE1" \
    "model.dino_codec.checkpoint_path=$CHECKPOINT" "args.output_dir=$OUTPUT" "args.real=true" "$@"
done
