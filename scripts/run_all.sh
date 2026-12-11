#!/usr/bin/env bash
# Full pipeline: main experiments on both datasets, then extraction and figures.
# Env: PYTHON, GPU, GPU_B (second GPU for parallel runs; omit to run sequentially),
#      RECHORUS_DIR, LOG_DIR
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
GPU_B=${GPU_B:-$GPU}
export PYTHON GPU RECHORUS_DIR LOG_DIR

if [ "$GPU" = "$GPU_B" ]; then
    echo '### running both datasets sequentially on GPU '"$GPU"
    bash "$REPO_DIR/scripts/run_grocery.sh"
    bash "$REPO_DIR/scripts/run_movielens.sh"
else
    echo '### running Grocery on GPU '"$GPU"' and MovieLens_1M on GPU '"$GPU_B"
    GPU="$GPU"   bash "$REPO_DIR/scripts/run_grocery.sh"   &
    pid_a=$!
    GPU="$GPU_B" bash "$REPO_DIR/scripts/run_movielens.sh" &
    pid_b=$!
    wait $pid_a; wait $pid_b
fi

echo '### extracting results'
"$PYTHON" "$REPO_DIR/extract_results.py"
echo '### generating figures'
"$PYTHON" "$REPO_DIR/make_plots.py"
"$PYTHON" "$REPO_DIR/compare_temperature.py"
