#!/usr/bin/env bash
set -euo pipefail
export METHOD=2446
exec bash "$(dirname "$0")/../../ctc/rd/ctc.sh" prepare
