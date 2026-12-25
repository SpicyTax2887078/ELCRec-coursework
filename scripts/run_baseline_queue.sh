#!/usr/bin/env bash
# Run a sequence of official-protocol baseline tasks on one GPU.
# usage: bash scripts/run_baseline_queue.sh <gpu> <Dataset:Model> [Dataset:Model ...]
set -u
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GPU=$1
shift
LOGDIR=${LOG_DIR:-$REPO_DIR/logs/baseline_official}
mkdir -p "$LOGDIR"
echo "[$(date '+%F %T')] QUEUE_START gpu=$GPU tasks=$*" >> "$LOGDIR/queue_status.txt"
for task in "$@"; do
  DS=${task%%:*}
  MODEL=${task##*:}
  bash "$REPO_DIR/scripts/run_baseline_official.sh" "$DS" "$MODEL" "$GPU"
done
echo "[$(date '+%F %T')] QUEUE_DONE gpu=$GPU tasks=$*" >> "$LOGDIR/queue_status.txt"
