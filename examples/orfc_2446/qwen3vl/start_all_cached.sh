#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# Run this inside the user's tmux session. Each GPU owns a sequential queue;
# the four queues run concurrently and resume saved checkpoints automatically.
root="$ORFC_SOURCE_ROOT"
logs="${ORFC_QWEN_LOG_DIR:-$PROJECT_ROOT/logs/orfc_2446/qwen3vl_slot9}"
worker=${ORFC_QWEN_WORKER:-$root/examples/orfc_2446/qwen3vl/run_rate_queue_cached.sh}
cache="${ORFC_QWEN_TEACHER_CACHE:-$ORFC_FEATURES_ROOT/qwen3vl_8b_instruct/blk08_teacher_blocks_bf16_b4}"

[[ -f "$cache/READY" ]] || { echo "Teacher cache is not ready: $cache" >&2; exit 2; }
[[ -f "$worker" ]] || { echo "Worker script not found: $worker" >&2; exit 2; }
mkdir -p "$logs"
exec 9>"$logs/start_all_cached.lock"
flock -n 9 || { echo 'Another start_all_cached.sh is already running.' >&2; exit 1; }

pids=()
stop_workers() {
  trap - INT TERM HUP
  echo 'Stopping all four queues; the last completed epoch checkpoints are kept.' >&2
  for pid in "${pids[@]}"; do
    kill -TERM -- "-$pid" 2>/dev/null || true
  done
  for pid in "${pids[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
  exit 130
}
trap stop_workers INT TERM HUP

launch() {
  local gpu=$1
  shift
  local log="$logs/worker_gpu${gpu}_manual.log"
  setsid bash "$worker" "$gpu" "$@" >>"$log" 2>&1 &
  local pid=$!
  pids+=("$pid")
  printf 'GPU %s: queue %s; PID %s; log %s\n' "$gpu" "$*" "$pid" "$log"
}

launch 0 4:32 2:32
launch 1 8:32 32:32
launch 2 16:32 4:64
launch 3 256:32
echo 'Four queues started. Keep this script running in tmux; Ctrl-C stops all queues.'

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    printf 'GPU %s queue completed.\n' "$i"
  else
    rc=$?
    printf 'GPU %s queue exited with status %s; see its log.\n' "$i" "$rc" >&2
    status=1
  fi
done
exit "$status"
