#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"

# Multiple workers may run this script on separate physical GPUs; flock gives
# each original ImageNet-trained checkpoint exactly one active COCO job.
gpu=${1:?usage: run_blk05_coco_ecvq.sh GPU_ID}
source_root="$ORFC_SOURCE_ROOT"
project_root="$PROJECT_ROOT"
artifact_dir="$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16/ctc_ecvq_blk05"
plan="$source_root/examples/orfc_2446/plan/dinov3/coco-val1k__dinov3-vitl16-slot6__ORFC__det.yaml"
python_bin="$PYTHON_BIN"
output_dir="$project_root/logs/orfc_2446/dinov3_blk05_ecvq"
mkdir -p "$output_dir/driver" "$output_dir/.locks"
cd "$source_root"
export PROJECT_ROOT="$project_root" PYTHONPATH="$source_root"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True

shopt -s nullglob
artifacts=("$artifact_dir"/*K256_emb32*lmbda0.5*.npz
           "$artifact_dir"/*K64_emb32*lmbda0.5*.npz
           "$artifact_dir"/*K16_emb32*lmbda0.5*.npz
           "$artifact_dir"/*K8_emb32*lmbda0.5*.npz
           "$artifact_dir"/*K4_emb32*lmbda0.5*.npz
           "$artifact_dir"/*.npz)
declare -A seen=()
for artifact in "${artifacts[@]}"; do
  [[ ${seen[$artifact]+present} ]] && continue
  seen[$artifact]=1
  stem=$(basename "$artifact" .npz)
  name="det_${stem}"
  exec {lock_fd}>"$output_dir/.locks/$name.lock"
  if ! flock -n "$lock_fd"; then
    exec {lock_fd}>&-
    continue
  fi
  if "$python_bin" examples/orfc_2446/dinov3/scripts/result_complete.py "$output_dir/$name/result.json" det; then
    echo "[skip] $name already completed"
    exec {lock_fd}>&-
    continue
  fi
  echo "[start] GPU=$gpu $name $(date -Is)"
  "$python_bin" -u -m cofai.engine.run_eval "$plan" \
    "name=$name" args.real=true args.multi_run=false \
    'description=ImageNet5k-trained DINOv3 blk05 ORFC with original ECVQ assignment on COCO val1k' \
    "args.output_dir=$output_dir" \
    model.dino_codec.type=examples.orfc_2446.ecvq_codec.ECVQOrthoRotationFeatureCodec \
    "model.dino_codec.orfc_weights_path=$artifact" \
    2>&1 | tee "$output_dir/driver/$name.log"
  "$python_bin" examples/orfc_2446/dinov3/scripts/result_complete.py "$output_dir/$name/result.json" det
  "$python_bin" examples/orfc_2446/dinov3/scripts/annotate_blk05_result.py "$output_dir/$name" "$artifact"
  echo "[done] GPU=$gpu $name $(date -Is)"
  exec {lock_fd}>&-
done
