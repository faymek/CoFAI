#!/usr/bin/env bash
set -euo pipefail
# Use PQFC's SOURCE_ROOT, PROJECT_ROOT and Python environment resolution.
python_override="${PYTHON:-}"
source "$(dirname "${BASH_SOURCE[0]}")/../../pqfc/scripts/_env.sh"
export PROJECT_ROOT="$(realpath "$PROJECT_ROOT")"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    runner=("$PYTHON_BIN")
elif [[ -n "$python_override" ]]; then
    read -r -a runner <<< "$python_override"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    runner=("$PROJECT_ROOT/.venv/bin/python")
elif [[ -f "$SOURCE_ROOT/.git" && -z "${VIRTUAL_ENV:-}" ]] &&
     common="$(git -C "$SOURCE_ROOT" rev-parse --git-common-dir)" &&
     [[ -x "$common/../.venv/bin/python" ]]; then
    # In a linked checkout, avoid creating an empty Poetry environment.
    runner=("$common/../.venv/bin/python")
else
    runner=(poetry -C "$PROJECT_ROOT" run python)
fi
exec "${runner[@]}" -m examples.ctc.rd.release "$@"
