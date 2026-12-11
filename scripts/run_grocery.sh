#!/usr/bin/env bash
# Main experiments + ablations on Grocery_and_Gourmet_Food.
# Env: PYTHON (default python3), GPU (default 0), RECHORUS_DIR, LOG_DIR
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
RECHORUS_DIR=${RECHORUS_DIR:-$REPO_DIR/ReChorus}
LOG_DIR=${LOG_DIR:-$REPO_DIR/logs/main}
DS=Grocery_and_Gourmet_Food

mkdir -p "$LOG_DIR" "$REPO_DIR/checkpoints"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$RECHORUS_DIR/src"

run() {
    local model=$1 extra=$2 tag=$3
    echo "[$(date '+%F %T')] START $tag"
    "$PYTHON" main.py --path ../data --dataset $DS --model_name $model \
        --gpu "$GPU" --epoch 300 --early_stop 40 --num_workers 0 \
        --batch_size 256 --eval_batch_size 256 --history_max 50 --emb_size 64 \
        --lr 0.001 --l2 0 --random_seed 0 --topk 5,10,20 --metric NDCG,HR \
        --main_metric NDCG@20 --test_epoch -1 \
        --num_layers 2 --num_heads 2 --dropout 0.5 \
        --cluster_weight 0.1 --instance_weight 0.1 --intent_weight 0.1 \
        --num_intents 256 --temperature 1.0 --mask_rate 0.2 \
        --save_final_results 0 \
        --log_file "$LOG_DIR/$tag.log" \
        --model_path "$REPO_DIR/checkpoints/$tag.pt" $extra \
        > "$LOG_DIR/$tag.out" 2>&1 || rc=$?
    echo "[$(date '+%F %T')] EXIT_${tag}=${rc:-0}"
    if [ "${rc:-0}" -ne 0 ]; then
        echo "ERROR: $tag failed with exit code $rc; see $LOG_DIR/$tag.out" >&2
        return $rc
    fi
}

# Main experiments
run ELCRec  "" main_${DS}_ELCRec
run SASRec  "" main_${DS}_SASRec
run GRU4Rec "" main_${DS}_GRU4Rec
# Ablations (full ELCRec reuses the main run above)
run ELCRec "--cluster_weight 0 --instance_weight 0 --intent_weight 0"        ablation_${DS}_B
run ELCRec "--cluster_weight 0 --instance_weight 0.1 --intent_weight 0.1"    ablation_${DS}_B_ICL
run ELCRec "--cluster_weight 0.1 --instance_weight 0 --intent_weight 0"      ablation_${DS}_B_ELCM
echo GROCERY_DONE
