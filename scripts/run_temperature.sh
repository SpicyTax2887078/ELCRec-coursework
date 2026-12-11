#!/usr/bin/env bash
# Single-variable control: Grocery ELCRec with temperature=0.2 (formal run uses 1.0).
# Everything except temperature and the output paths matches scripts/run_grocery.sh.
# Env: PYTHON (default python3), GPU (default 0), RECHORUS_DIR, LOG_DIR, CKPT_DIR
set -uo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
RECHORUS_DIR=${RECHORUS_DIR:-$REPO_DIR/ReChorus}
LOG_DIR=${LOG_DIR:-$REPO_DIR/logs/temperature}
CKPT_DIR=${CKPT_DIR:-$REPO_DIR/checkpoints/temperature}
TAG=grocery_tau02

mkdir -p "$LOG_DIR" "$CKPT_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$RECHORUS_DIR/src"

echo "[$(date '+%F %T')] START $TAG"
"$PYTHON" main.py --path ../data --dataset Grocery_and_Gourmet_Food --model_name ELCRec \
    --gpu "$GPU" --epoch 300 --early_stop 40 --num_workers 0 \
    --batch_size 256 --eval_batch_size 256 --history_max 50 --emb_size 64 \
    --lr 0.001 --l2 0 --random_seed 0 --topk 5,10,20 --metric NDCG,HR \
    --main_metric NDCG@20 --test_epoch -1 \
    --num_layers 2 --num_heads 2 --dropout 0.5 \
    --cluster_weight 0.1 --instance_weight 0.1 --intent_weight 0.1 \
    --num_intents 256 --temperature 0.2 --mask_rate 0.2 \
    --test_all 0 --load 0 --train 1 --save_final_results 0 \
    --log_file "$LOG_DIR/$TAG.log" \
    --model_path "$CKPT_DIR/$TAG.pt" \
    > "$LOG_DIR/$TAG.out" 2>&1
rc=$?
echo "[$(date '+%F %T')] EXIT_${TAG}=$rc"
echo TEMPERATURE_DONE
exit $rc
