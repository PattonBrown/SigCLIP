#!/usr/bin/env bash
set -euo pipefail

# Smoke-test loop over common backbones.
# NOTE: adapters are backbone-dependent (projection_dim), so you should train a checkpoint for each model_id.

DATA_ROOT="./dataset"
DEVICE="0"

MODELS=(
  "google/siglip-large-patch16-384"
  "google/siglip2-large-patch16-384"
  "google/siglip-so400m-patch14-384"
)

# quick smoke-training (VERY SMALL) — edit as needed
k_shots=4
epoch=1
batch_size=2
learning_rate=1e-4
n_ctx=12
vl_reduction=4
pq_mid_dim=128
FLAGS="--visual_learner --textual_learner --pq_learner --pq_context"

for MODEL_ID in "${MODELS[@]}"; do
  MODEL_TAG=$(echo "${MODEL_ID}" | sed 's#[/ -]#_#g')
  SAVE_DIR="./sigclip_checkpoints/mvtec_${MODEL_TAG}_smoke"
  mkdir -p "${SAVE_DIR}"

  echo "==== Training (smoke) ${MODEL_ID} ===="
  CUDA_VISIBLE_DEVICES="${DEVICE}" python train.py \
    --dataset mvtec \
    --train_data_path "${DATA_ROOT}/mvtec" \
    --save_path "${SAVE_DIR}" \
    --pretrained_model "${MODEL_ID}" \
    --k_shots "${k_shots}" \
    --epoch "${epoch}" \
    --batch_size "${batch_size}" \
    --learning_rate "${learning_rate}" \
    --n_ctx "${n_ctx}" \
    --vl_reduction "${vl_reduction}" \
    --pq_mid_dim "${pq_mid_dim}" \
    ${FLAGS}

  CKPT="${SAVE_DIR}/epoch_${epoch}.pth"
  OUT="./results/mvtec_${MODEL_TAG}_smoke"
  mkdir -p "${OUT}"

  echo "==== Testing ${MODEL_ID} ===="
  CUDA_VISIBLE_DEVICES="${DEVICE}" python test.py \
    --dataset mvtec \
    --test_data_path "${DATA_ROOT}/mvtec" \
    --save_path "${OUT}" \
    --checkpoint_path "${CKPT}" \
    --pretrained_model "${MODEL_ID}" \
    --k_shots "${k_shots}" \
    --batch_size "${batch_size}" \
    --n_ctx "${n_ctx}" \
    --vl_reduction "${vl_reduction}" \
    --pq_mid_dim "${pq_mid_dim}" \
    --eval_metrics I-AUROC I-AP I-F1max P-AUROC P-AP P-F1max P-AUPRO \
    ${FLAGS}

  echo "OK: ${MODEL_ID} -> ${OUT}"
done
