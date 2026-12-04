#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../../.." && pwd)"
N="${1:?usage: run_stage2.sh N [train options]}";shift
bash "$DIR/tokenpq_train_stage2.sh" "$N" "$@"
export CHECKPOINT="${OUTPUT_DIR:-$ROOT/weights/tokenpq/dinov3/stage2_N$N}/best.pt"
bash "$DIR/tokenpq_eval_stage2.sh" "$N"
