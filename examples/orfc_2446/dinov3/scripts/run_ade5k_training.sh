#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
gpu=${1:?GPU ID is required}
codebook=${2:?codebook K is required}
root="$ORFC_SOURCE_ROOT"
project="$PROJECT_ROOT"
weights="$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16_ade5k_slot6"
export PROJECT_ROOT="$project" PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$root"
run_one() {
  local rate_lambda=$1
  local out="$weights/K${codebook}_e32_l${rate_lambda}_reg2rest_postln_lr0.0003_s42"
  local resume=()
  if [[ -f "$out/last.pt" ]]; then resume+=(--resume); fi
  "$PYTHON_BIN" -u examples/orfc_2446/dinov3/scripts/train_ade5k_slot6.py \
    --K "$codebook" --lmbda "$rate_lambda" "${resume[@]}"
}
case "$codebook" in
  4) run_one 0.5 ;;
  8) run_one 3 ;;
  16) run_one 5 ;;
  256) run_one 40 ;;
  *) echo "No calibrated lambda for K=$codebook" >&2; exit 2 ;;
esac
