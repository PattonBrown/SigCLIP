#!/usr/bin/env bash
set -euo pipefail

# ====== Edit these ======

DATA_ROOT="/home/sixiang/anjieli"            # should contain mvtec/ and visa/
MODEL_ID="google/siglip-large-patch16-384"
DEVICE="0"
CKPT_PATH="./sigclip_checkpoints/CHANGE_ME/epoch_50.pth"

# ====== Hyperparams ======
n_ctx=12
vl_reduction=4
pq_mid_dim=128
k_shots=4
batch_size=2

FLAGS="--visual_learner --textual_learner --pq_learner --pq_context"

MODEL_TAG=$(echo "${MODEL_ID}" | sed 's#[/ -]#_#g')
SAVE_DIR="./results/mvtec_${MODEL_TAG}_shot${k_shots}"
mkdir -p "${SAVE_DIR}"

CUDA_VISIBLE_DEVICES="${DEVICE}" python test.py \
  --dataset mvtec \
  --test_data_path "${DATA_ROOT}/mvtec" \
  --save_path "${SAVE_DIR}" \
  --checkpoint_path "${CKPT_PATH}" \
  --pretrained_model "${MODEL_ID}" \
  --k_shots "${k_shots}" \
  --batch_size "${batch_size}" \
  --n_ctx "${n_ctx}" \
  --vl_reduction "${vl_reduction}" \
  --pq_mid_dim "${pq_mid_dim}" \
  --eval_metrics I-AUROC I-AP I-F1max P-AUROC P-AP P-F1max P-AUPRO \
  ${FLAGS}

echo "Done. Results in: ${SAVE_DIR}"
