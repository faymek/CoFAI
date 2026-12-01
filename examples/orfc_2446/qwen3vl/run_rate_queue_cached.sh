#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# Resume existing or start queued rate points using the verified teacher cache.
# Usage: bash run_rate_queue_cached.sh GPU_ID K:e [K:e ...]
gpu=${1:?GPU ID required}
shift
if (($# == 0)); then echo 'At least one K:e configuration is required' >&2; exit 2; fi
root="$ORFC_SOURCE_ROOT"
project="$PROJECT_ROOT"
weights="$ORFC_CHECKPOINTS_ROOT/qwen3vl_8b_instruct_slot9"
cache="${ORFC_QWEN_TEACHER_CACHE:-$ORFC_FEATURES_ROOT/qwen3vl_8b_instruct/blk08_teacher_blocks_bf16_b4}"
python="$PYTHON_BIN"
logs="$project/logs/orfc_2446/qwen3vl_slot9"
[[ -f "$cache/READY" ]] || { echo "Teacher cache is not ready: $cache" >&2; exit 2; }
mkdir -p "$weights/opq_init" "$logs"
cd "$root"
export PROJECT_ROOT="$project" PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for config in "$@"; do
  IFS=: read -r K embedding_dim <<< "$config"
  [[ "$K" =~ ^[0-9]+$ && "$embedding_dim" =~ ^[0-9]+$ ]] || { echo "Invalid config: $config" >&2; exit 2; }
  warm="$weights/opq_init/blk08_K${K}_e${embedding_dim}_imagenet4800_s42.npz"
  name="K${K}_e${embedding_dim}_lmbda0.5"
  run="$weights/blk08_K${K}_e${embedding_dim}_lmbda0.5_lr0.0003_delta_l_ref_blocks_pf0.0_s42"
  if [[ ! -f "$warm" ]]; then
    echo "[$(date -Is)] start OPQ $name on GPU $gpu"
    "$python" -u -m examples.orfc_2446.qwen3vl.init_opq_slot9 \
      --device cuda:0 --K "$K" --embedding-dim "$embedding_dim" --output "$warm" \
      2>&1 | tee -a "$logs/${name}_opq.log"
  fi
  resume=()
  if [[ -f "$run/training_state.pt" ]]; then
    resume=(--resume --resume-perf-override)
  fi
  echo "[$(date -Is)] start optimized ORFC $name on GPU $gpu resume=${resume[*]:-no}"
  "$python" -u -m examples.orfc_2446.qwen3vl.train_slot9 \
    --device cuda:0 --K "$K" --embedding-dim "$embedding_dim" \
    --lmbda 0.5 --lr 0.0003 --epochs 100 --batch-size 4 --max-batch-tokens 10000 \
    --tail-checkpoint-segments 0 --teacher-cache-dir "$cache" --warm-start-npz "$warm" \
    "${resume[@]}" 2>&1 | tee -a "$logs/${name}_train.log"
  echo "[$(date -Is)] completed optimized ORFC $name on GPU $gpu"
done
