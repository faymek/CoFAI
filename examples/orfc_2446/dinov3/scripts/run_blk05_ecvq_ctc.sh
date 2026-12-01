#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"

# Each invocation owns one GPU and one dataset. Run ADE and NYU concurrently.
gpu_id=${1:?usage: run_blk05_ecvq_ctc.sh GPU_ID ade\|nyu}
task=${2:?usage: run_blk05_ecvq_ctc.sh GPU_ID ade\|nyu}
source_root="$ORFC_SOURCE_ROOT"
project_root="$PROJECT_ROOT"
artifact_dir="$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16/ctc_ecvq_blk05"
python_bin="$PYTHON_BIN"
output_dir="$project_root/logs/orfc_2446/dinov3_blk05_ecvq"
case "$task" in
  ade) plan="$source_root/examples/orfc_2446/plan/dinov3/ade20k-val__dinov3-vitl16-slot6__ORFC__semseg.yaml" ;;
  nyu) plan="$source_root/examples/orfc_2446/plan/dinov3/nyuv2-val__dinov3-vitl16-slot6__ORFC__depth.yaml" ;;
  *) echo "Unknown task: $task" >&2; exit 2 ;;
esac
mkdir -p "$output_dir/driver" "$output_dir/.locks"
cd "$source_root"
export PROJECT_ROOT="$project_root" PYTHONPATH="$source_root"
export CUDA_VISIBLE_DEVICES="$gpu_id" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# Put common high-rate and e32 models first, followed by the remaining rates.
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
  run_name="${task}_${stem}"
  # Optional exact run-name exclusions support a safe handover from older,
  # non-locking queues whose current jobs are still finishing.
  case " ${ORFC_EXCLUDE_RUNS:-} " in
    *" $run_name "*) echo "[handover skip] $run_name"; continue ;;
  esac
  # A lock is held for the whole run, allowing multiple workers per task.
  exec {lock_fd}>"$output_dir/.locks/$run_name.lock"
  if ! flock -n "$lock_fd"; then
    exec {lock_fd}>&-
    continue
  fi
  if "$python_bin" examples/orfc_2446/dinov3/scripts/result_complete.py \
      "$output_dir/$run_name/result.json" "$task"; then
    echo "[skip] $run_name already completed"
    exec {lock_fd}>&-
    continue
  fi
  echo "[start] $run_name $(date -Is)"
  "$python_bin" -m cofai.engine.run_eval "$plan" \
    "name=$run_name" args.real=true args.multi_run=false \
    'description=ImageNet5k-trained DINOv3 blk05 ORFC with original ECVQ assignment' \
    "args.output_dir=$output_dir" \
    model.dino_codec.type=examples.orfc_2446.ecvq_codec.ECVQOrthoRotationFeatureCodec \
    "model.dino_codec.orfc_weights_path=$artifact" \
    2>&1 | tee "$output_dir/driver/$run_name.log"
  "$python_bin" examples/orfc_2446/dinov3/scripts/annotate_blk05_result.py \
    "$output_dir/$run_name" "$artifact"
  echo "[done] $run_name $(date -Is)"
  exec {lock_fd}>&-
done
"$python_bin" examples/orfc_2446/dinov3/scripts/summarize_blk05_ecvq.py "$output_dir"
