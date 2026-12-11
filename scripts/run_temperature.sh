#!/usr/bin/env bash
# ELCRec temperature candidates for both datasets -- a configuration check, not a
# separate study. Only the temperature changes relative to the formal runs.
#
# The formal ELCRec temperature per dataset is selected on validation NDCG@20 and
# fixed in configs.py. This script re-runs the candidates so the choice can be
# reproduced and audited; it never writes into the formal results.
#
# Env: PYTHON (default python3), GPU (default 0), RECHORUS_DIR,
#      LOG_DIR (default <repo>/logs/temperature), CKPT_DIR (default <repo>/checkpoints/temperature)
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
RECHORUS_DIR=${RECHORUS_DIR:-$REPO_DIR/ReChorus}
LOG_DIR=${LOG_DIR:-$REPO_DIR/logs/temperature}
CKPT_DIR=${CKPT_DIR:-$REPO_DIR/checkpoints/temperature}

mkdir -p "$LOG_DIR" "$CKPT_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$RECHORUS_DIR/src"

run_tau() {
    local ds=$1 tag=$2
    echo "[$(date '+%F %T')] START $tag"
    "$PYTHON" main.py --path ../data --dataset "$ds" --model_name ELCRec \
        --gpu "$GPU" --epoch 300 --early_stop 40 --num_workers 0 \
        --batch_size 256 --eval_batch_size 256 --history_max 50 --emb_size 64 \
        --lr 0.001 --l2 0 --random_seed 0 --topk 5,10,20 --metric NDCG,HR \
        --main_metric NDCG@20 --test_epoch -1 \
        --num_layers 2 --num_heads 2 --dropout 0.5 \
        --cluster_weight 0.1 --instance_weight 0.1 --intent_weight 0.1 \
        --num_intents 256 --temperature 0.2 --mask_rate 0.2 \
        --save_final_results 0 \
        --log_file "$LOG_DIR/$tag.log" \
        --model_path "$CKPT_DIR/$tag.pt" \
        > "$LOG_DIR/$tag.out" 2>&1 || rc=$?
    echo "[$(date '+%F %T')] EXIT_${tag}=${rc:-0}"
    if [ "${rc:-0}" -ne 0 ]; then
        echo "ERROR: $tag failed with exit code $rc; see $LOG_DIR/$tag.out" >&2
        return $rc
    fi
}

# tau=0.2 candidates; the tau=1.0 references are the formal runs in logs/main.
run_tau Grocery_and_Gourmet_Food grocery_tau02
run_tau MovieLens_1M movielens1m_tau02
echo TEMPERATURE_DONE
