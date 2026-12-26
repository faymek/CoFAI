#!/usr/bin/env bash
# Run the six PQFCv2 plans sequentially on the visible GPU.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
output_dir="${OUTPUT_DIR:-$PROJECT_ROOT/logs/pqfcv2}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    runner=("$PYTHON_BIN" -m cofai.engine.run_eval)
else
    runner=(poetry run cofai-eval)
fi
for plan in examples/pqfcv2/plan/*/*.yaml; do
    echo "Running $plan"
    "${runner[@]}" "$plan" args.real=true args.multi_run=true "args.output_dir=$output_dir"
done
