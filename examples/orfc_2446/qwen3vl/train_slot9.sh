#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
# Example: GPU=3 K=64 EMBEDDING_DIM=32 LAMBDA=0.5 bash train_slot9.sh
# Run distinct K values sequentially or in separately assigned GPU processes.
CODE_ROOT="$ORFC_SOURCE_ROOT"
PYTHON="$PYTHON_BIN"
export PROJECT_ROOT
export PYTHONPATH="$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
GPU=${GPU:-3}
K=${K:-64}
EMBEDDING_DIM=${EMBEDDING_DIM:-32}
LAMBDA=${LAMBDA:-0.5}
cd "$CODE_ROOT"
exec "$PYTHON" -u examples/orfc_2446/qwen3vl/train_slot9.py --device "cuda:$GPU" --K "$K" --embedding-dim "$EMBEDDING_DIM" --lmbda "$LAMBDA" "$@"
