#!/usr/bin/env bash
set -euo pipefail
export METHOD=2572
exec bash "$(dirname "$0")/../../ctc/rd/ctc.sh" prepare
