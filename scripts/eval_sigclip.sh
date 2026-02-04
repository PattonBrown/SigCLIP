#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="/home/sixiang/anjieli/visa"
MODEL_ID="google/siglip-large-patch16-384"
CKPT="./sigclip_checkpoints/ddp_mvtec_siglip_large/epoch_50.pth"

# 你想把每个shot的结果都落盘到独立目录
BASE_SAVE="./results/mvtec_siglip_large_epoch50"

# 0-shot：不要PQ
SAVE_DIR="${BASE_SAVE}_shot0"
mkdir -p "${SAVE_DIR}"
CUDA_VISIBLE_DEVICES=0 python test.py \
  --dataset visa \
  --test_data_path "${DATA_ROOT}" \
  --save_path "${SAVE_DIR}" \
  --pretrained_model "${MODEL_ID}" \
  --checkpoint_path "${CKPT}" \
  --k_shots 0 \
  --batch_size 8 \
  --visual_learner --textual_learner \
  --sigma 4 \
  --fusion_type average_mean

# 1/2/3/4-shot：启用PQ
for K in 1 2 3 4; do
  SAVE_DIR="${BASE_SAVE}_shot${K}"
  mkdir -p "${SAVE_DIR}"
  CUDA_VISIBLE_DEVICES=0 python test.py \
    --dataset visa \
    --test_data_path "${DATA_ROOT}" \
    --save_path "${SAVE_DIR}" \
    --pretrained_model "${MODEL_ID}" \
    --checkpoint_path "${CKPT}" \
    --k_shots "${K}" \
    --batch_size 8 \
    --visual_learner --textual_learner --pq_learner --pq_context \
    --sigma 4 \
    --fusion_type average_mean
done
