#!/usr/bin/env bash
set -euo pipefail

# ====== Edit these ======
DATA_ROOT="/home/sixiang/anjieli"         # should contain mvtec/ and visa/
MODEL_ID="google/siglip-large-patch16-384"

# Use all 8 GPUs
DEVICES="0,1,2,3,4,5,6,7"
NPROC=8

# ====== Hyperparams ======
n_ctx=12
vl_reduction=4
pq_mid_dim=128
k_shots=4
epoch=50
batch_size=1          # ✅建议先用1跑通；每卡1 => 有效batch=8
learning_rate=1e-4

FLAGS="--visual_learner --textual_learner --pq_learner --pq_context"

MODEL_TAG=$(echo "${MODEL_ID}" | sed 's#[/ -]#_#g')

# ---- Train on MVTec ----
SAVE_DIR="./sigclip_checkpoints/ddp_mvtec_${MODEL_TAG}_ctx${n_ctx}_vr${vl_reduction}_pq${pq_mid_dim}_shot${k_shots}_2"
mkdir -p "${SAVE_DIR}"

# Reduce fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Run DDP
CUDA_VISIBLE_DEVICES="${DEVICES}" \
torchrun --standalone --nproc_per_node=${NPROC} train.py \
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

echo "Done. Checkpoints in: ${SAVE_DIR}"
