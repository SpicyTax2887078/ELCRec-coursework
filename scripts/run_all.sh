#!/usr/bin/env bash
# Full pipeline: main experiments and ablations, temperature control, then extraction and figures.
# Env: PYTHON, GPU, GPU_B (second GPU for parallel main runs; defaults to GPU),
#      TEMP_GPU (GPU for the temperature control; defaults to GPU),
#      RECHORUS_DIR, LOG_DIR
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
GPU_B=${GPU_B:-$GPU}
TEMP_GPU=${TEMP_GPU:-$GPU}
export PYTHON GPU GPU_B TEMP_GPU RECHORUS_DIR LOG_DIR

echo '### 1/4 main experiments and ablations'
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

echo '### 2/4 temperature control (Grocery ELCRec, tau=0.2) on GPU '"$TEMP_GPU"
GPU="$TEMP_GPU" bash "$REPO_DIR/scripts/run_temperature.sh"

echo '### 3/4 extracting results'
"$PYTHON" "$REPO_DIR/extract_results.py"
"$PYTHON" "$REPO_DIR/compare_temperature.py"

echo '### 4/4 generating figures'
"$PYTHON" "$REPO_DIR/make_plots.py"
