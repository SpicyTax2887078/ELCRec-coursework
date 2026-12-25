#!/usr/bin/env bash
# Official-protocol baselines: SASRecOfficial / GRU4RecOfficial
# usage: bash scripts/run_baseline_official.sh <dataset> <SASRecOfficial|GRU4RecOfficial> <gpu> [epoch_override]
# Env: PYTHON (default python3), RECHORUS_DIR, LOG_DIR, CKPT_DIR
set -u
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
RECHORUS_DIR=${RECHORUS_DIR:-$REPO_DIR/ReChorus}
LOGDIR=${LOG_DIR:-$REPO_DIR/logs/baseline_official}
CKPT_DIR=${CKPT_DIR:-$REPO_DIR/checkpoints/baseline_official}
DS=$1
MODEL=$2
GPU=$3
EPOCH=${4:-300}
mkdir -p "$LOGDIR" "$CKPT_DIR"
TAG=baseline_${DS}_${MODEL}
echo "[$(date '+%F %T')] START $TAG on GPU $GPU" >> "$LOGDIR/status.txt"

COMMON="--path ../data --dataset $DS --gpu $GPU --epoch $EPOCH --early_stop 40 --num_workers 0 --batch_size 256 --eval_batch_size 256 --lr 0.001 --l2 0 --random_seed 1 --max_seq_length 50 --initializer_range 0.02 --save_final_results 0 --topk 5,10,20 --metric NDCG,HR --main_metric NDCG@20 --test_epoch -1 --load 0 --train 1 --model_path $CKPT_DIR/${TAG}.pt --log_file $LOGDIR/${TAG}.log"

cd "$RECHORUS_DIR/src"
if [ "$MODEL" = "SASRecOfficial" ]; then
  case "$DS" in
    Beauty)              NL=1 ;;
    Sports_and_Outdoors) NL=2 ;;
    Toys_and_Games)      NL=3 ;;
    Yelp)                NL=2 ;;
    *) echo "unknown dataset $DS"; exit 1 ;;
  esac
  $PYTHON main.py --model_name SASRecOfficial $COMMON \
    --hidden_size 64 --num_hidden_layers "$NL" --num_attention_heads 2 \
    --hidden_dropout_prob 0.5 --attention_probs_dropout_prob 0.5 \
    --hidden_act gelu > "$LOGDIR/${TAG}.out" 2>&1
elif [ "$MODEL" = "GRU4RecOfficial" ]; then
  $PYTHON main.py --model_name GRU4RecOfficial $COMMON \
    --emb_size 64 --hidden_size 64 > "$LOGDIR/${TAG}.out" 2>&1
else
  echo "unknown model $MODEL"; exit 1
fi
CODE=$?
echo "[$(date '+%F %T')] EXIT_${TAG}=$CODE" >> "$LOGDIR/status.txt"
exit $CODE
