#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# Usage: bash run_rate_queue.sh GPU_ID K:e [K:e ...]
# Each worker owns a physical GPU and runs its assigned points sequentially.
gpu=${1:?GPU ID required}
shift
if (($# == 0)); then echo 'At least one K:e configuration is required' >&2; exit 2; fi
root="$ORFC_SOURCE_ROOT"
project="$PROJECT_ROOT"
weights="$ORFC_CHECKPOINTS_ROOT/qwen3vl_8b_instruct_slot9"
python="$PYTHON_BIN"
logs="$project/logs/orfc_2446/qwen3vl_slot9"
mkdir -p "$weights/opq_init" "$logs"
cd "$root"
export PROJECT_ROOT="$project" PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

for config in "$@"; do
  IFS=: read -r K embedding_dim <<< "$config"
  [[ "$K" =~ ^[0-9]+$ && "$embedding_dim" =~ ^[0-9]+$ ]] || { echo "Invalid config: $config" >&2; exit 2; }
  warm="$weights/opq_init/blk08_K${K}_e${embedding_dim}_imagenet4800_s42.npz"
  name="K${K}_e${embedding_dim}_lmbda0.5"
  if [[ ! -f "$warm" ]]; then
    echo "[$(date -Is)] start OPQ $name on GPU $gpu"
    "$python" -u -m examples.orfc_2446.qwen3vl.init_opq_slot9 \
      --device cuda:0 --K "$K" --embedding-dim "$embedding_dim" --output "$warm" \
      2>&1 | tee "$logs/${name}_opq.log"
  fi
  echo "[$(date -Is)] start ORFC $name on GPU $gpu"
  "$python" -u -m examples.orfc_2446.qwen3vl.train_slot9 \
    --device cuda:0 --K "$K" --embedding-dim "$embedding_dim" \
    --lmbda 0.5 --lr 0.0003 --epochs 100 --batch-size 2 \
    --max-batch-tokens 10000 --warm-start-npz "$warm" \
    2>&1 | tee "$logs/${name}_train.log"
  echo "[$(date -Is)] completed ORFC $name on GPU $gpu"
done
