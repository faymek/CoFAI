#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../pqfc/scripts/_env.sh"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
base="$SOURCE_ROOT/examples/orfc_2446"
read -ra runner <<< "$PYTHON"
if [[ -n "${PYTHON_BIN:-}" ]]; then runner=("$PYTHON_BIN"); fi
exec "${runner[@]}" "$SOURCE_ROOT/examples/ctc/run_eval_plans.py" "$base"/plan/dinov3/*-slot24__ORFC__*.yaml "$base"/shallow/plan/*.yaml
