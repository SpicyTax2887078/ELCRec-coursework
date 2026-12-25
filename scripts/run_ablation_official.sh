#!/usr/bin/env bash
# Official-protocol ELCRec ablation variants: B_ICL / B_ELCM / B
# usage: bash scripts/run_ablation_official.sh <dataset> <B_ICL|B_ELCM|B> <gpu> [epoch_override]
# Env: PYTHON (default python3), RECHORUS_DIR, LOG_DIR, CKPT_DIR
set -u
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
RECHORUS_DIR=${RECHORUS_DIR:-$REPO_DIR/ReChorus}
LOGDIR=${LOG_DIR:-$REPO_DIR/logs/ablation_official}
CKPT_DIR=${CKPT_DIR:-$REPO_DIR/checkpoints/ablation_official}
DS=$1
VAR=$2
GPU=$3
EPOCH=${4:-300}
case "$DS" in
  Sports_and_Outdoors) NL=2; NC=512; TO=1;   PROT=concat ;;
  Beauty)              NL=1; NC=256; TO=10;  PROT=shift  ;;
  Toys_and_Games)      NL=3; NC=512; TO=1;   PROT=concat ;;
  Yelp)                NL=2; NC=256; TO=0.1; PROT=concat ;;
  *) echo "unknown dataset $DS"; exit 1 ;;
esac
case "$VAR" in
  B_ICL)  CF=0.1; INT=0.1; TOV=0 ;;
  B_ELCM) CF=0;   INT=0;   TOV=$TO ;;
  B)      CF=0;   INT=0;   TOV=0 ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac
mkdir -p "$LOGDIR" "$CKPT_DIR"
TAG=ablation_${DS}_${VAR}
echo "[$(date '+%F %T')] START $TAG on GPU $GPU CF=$CF INT=$INT TO=$TOV NL=$NL NC=$NC PROT=$PROT EPOCH=$EPOCH" >> "$LOGDIR/status.txt"
cd "$RECHORUS_DIR/src"
"$PYTHON" main.py --model_name ELCRecOfficial --path ../data --dataset "$DS" \
  --gpu "$GPU" --epoch "$EPOCH" --early_stop 40 --num_workers 0 \
  --batch_size 256 --eval_batch_size 256 --lr 0.001 --l2 0 --random_seed 1 \
  --hidden_size 64 --num_hidden_layers "$NL" --num_attention_heads 2 \
  --hidden_dropout_prob 0.5 --attention_probs_dropout_prob 0.5 \
  --hidden_act gelu --initializer_range 0.02 --max_seq_length 50 \
  --rec_weight 1.0 --cf_weight "$CF" --intent_cf_weight "$INT" --temperature 1.0 \
  --contrast_type Hybrid --augment_type random --tao 0.2 --gamma 0.7 --beta 0.2 --n_views 2 \
  --num_intent_clusters "$NC" --trade_off "$TOV" --prototype "$PROT" \
  --seq_representation_type mean --seq_representation_instancecl_type concatenate \
  --warm_up_epoches 0 --noise_ratio 0 --training_data_ratio 1.0 \
  --weight_decay 0 --adam_beta1 0.9 --adam_beta2 0.999 \
  --save_final_results 0 --topk 5,10,20 --metric NDCG,HR --main_metric NDCG@20 \
  --test_epoch -1 --load 0 --train 1 \
  --model_path "$CKPT_DIR/${TAG}.pt" \
  --log_file "$LOGDIR/${TAG}.log" > "$LOGDIR/${TAG}.out" 2>&1
CODE=$?
echo "[$(date '+%F %T')] EXIT_${TAG}=$CODE" >> "$LOGDIR/status.txt"
exit $CODE
