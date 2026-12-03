#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
N="${1:?usage: eval_stage2.sh N [hydra overrides]}";shift
export PROJECT_ROOT="$ROOT" PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
WEIGHTS="${DINOV3_WEIGHTS:?Set DINOV3_WEIGHTS}"
STAGE1="${STAGE1:-$ROOT/weights/tokenpq/dinov3/TokenPQ_stage1_K2048_e8.npz}"
CHECKPOINT="${CHECKPOINT:-$ROOT/weights/tokenpq/dinov3/TokenPQ_stage2_N$N.pt}"
OUTPUT="${EVAL_OUTPUT:-$ROOT/logs/tokenpq/stage2_N$N}"
COMMON=("args.real=true" "args.output_dir=$OUTPUT" "model.dino_codec.stage1_path=$STAGE1" "model.dino_codec.checkpoint_path=$CHECKPOINT" "model.dino_backbone.ckpt_path=$WEIGHTS/backbone/dinov3_vitl16_pretrain_lvd1689m.safetensors")
"${PYTHON_BIN:-python}" -m cofai.engine.run_eval --config-dir="$ROOT/examples/pqfcv2/plan" --config-name=nyuv2-tokenpq-stage2 "${COMMON[@]}" "dataset.root=${NYU_ROOT:?Set NYU_ROOT}" "model.heads.depth.checkpoint=$WEIGHTS/dpt_head/dinov3_vitl16_depth_nyuv2_linear_head.pth" "$@"
"${PYTHON_BIN:-python}" -m cofai.engine.run_eval --config-dir="$ROOT/examples/pqfcv2/plan" --config-name=ade20k-tokenpq-stage2 "${COMMON[@]}" "dataset.root=${ADE_ROOT:?Set ADE_ROOT}" "model.heads.semseg.checkpoint=$WEIGHTS/semseg_head/dinov3_vitl16_semseg_ade20k_linear_head.pth" "$@"
