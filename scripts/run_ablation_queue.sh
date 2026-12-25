#!/usr/bin/env bash
# Run a sequence of official-protocol ablation tasks on one GPU.
# usage: bash scripts/run_ablation_queue.sh <gpu> <Dataset:Variant> [Dataset:Variant ...]
set -u
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
GPU=$1
shift
LOGDIR=${LOG_DIR:-$REPO_DIR/logs/ablation_official}
mkdir -p "$LOGDIR"
echo "[$(date '+%F %T')] QUEUE_START gpu=$GPU tasks=$*" >> "$LOGDIR/queue_status.txt"
for task in "$@"; do
  DS=${task%%:*}
  VAR=${task##*:}
  bash "$REPO_DIR/scripts/run_ablation_official.sh" "$DS" "$VAR" "$GPU"
done
echo "[$(date '+%F %T')] QUEUE_DONE gpu=$GPU tasks=$*" >> "$LOGDIR/queue_status.txt"
