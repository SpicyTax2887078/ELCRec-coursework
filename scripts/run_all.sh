#!/usr/bin/env bash
# Default pipeline: the six main experiments (2 datasets x 3 models), then the
# result extraction and the main figures.
#
# Env: PYTHON        interpreter (default python3)
#      GPU           GPU for the first run (default 0)
#      GPU_B         second GPU; if different from GPU the two datasets run in
#                    parallel, otherwise sequentially (default: same as GPU)
#      RECHORUS_DIR  ReChorus checkout (default: <repo>/ReChorus)
#      LOG_DIR       where the training logs are written (default: <repo>/logs/main)
#
# The supplementary temperature experiment is not part of this pipeline; run
# scripts/run_temperature.sh and compare_temperature.py separately (see README).
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
GPU_B=${GPU_B:-$GPU}
LOG_DIR=${LOG_DIR:-$REPO_DIR/logs/main}
export PYTHON GPU GPU_B LOG_DIR RECHORUS_DIR

echo '### 1/3 main experiments'
if [ "$GPU" = "$GPU_B" ]; then
    echo '    running both datasets sequentially on GPU '"$GPU"
    bash "$REPO_DIR/scripts/run_grocery.sh"
    bash "$REPO_DIR/scripts/run_movielens.sh"
else
    echo '    running Grocery on GPU '"$GPU"' and MovieLens_1M on GPU '"$GPU_B"
    GPU="$GPU"   bash "$REPO_DIR/scripts/run_grocery.sh"   &
    pid_a=$!
    GPU="$GPU_B" bash "$REPO_DIR/scripts/run_movielens.sh" &
    pid_b=$!
    status_a=0
    status_b=0
    wait $pid_a || status_a=$?
    wait $pid_b || status_b=$?
    if [ $status_a -ne 0 ] || [ $status_b -ne 0 ]; then
        echo "ERROR: main runs failed (grocery=$status_a, movielens=$status_b)" >&2
        exit 1
    fi
fi

echo '### 2/3 extracting main results'
"$PYTHON" "$REPO_DIR/extract_results.py" --log-dir "$LOG_DIR"

echo '### 3/3 generating main figures'
"$PYTHON" "$REPO_DIR/make_plots.py"
