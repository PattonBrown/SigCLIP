#!/usr/bin/env bash
set -euo pipefail

# =======================
# DATA ROOT (改成你的数据根目录)
# =======================
DATA_ROOT="/home/sixiang/anjieli"
VISA_DIR="visa"      # 你的 VisA 目录名（你这里就是 VisA）
MVTEC_DIR="mvtec"    # 你的 MVTec 目录名：如果实际是 MVTec，就改成 "MVTec"

# =======================
# 8 GPUs
# =======================
GPUS=(0 1 2 3 4 5 6 7)
MAX_JOBS=${#GPUS[@]}

# =======================
# Hyperparams (保持论文/作者默认)
# =======================
n_ctx=12
vl_reduction=4
pq_mid_dim=128
batch_size=8
image_size=518
features_list=(6 12 18 24)
flags="--visual_learner --textual_learner --pq_learner --pq_context"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_one () {
  local gpu="$1"
  local train_on="$2"    # checkpoint 的 train_on_*
  local test_name="$3"   # --dataset (用小写：visa/mvtec)
  local test_path="$4"   # --test_data_path
  local shot="$5"
  local seed="$6"

  local base_dir="${n_ctx}_${vl_reduction}_${pq_mid_dim}_train_on_${train_on}_3adapters_batch8"
  local model_dir="./adaptclip_checkpoints/${base_dir}"
  local save_dir="./results/${base_dir}/${test_name}/shot${shot}_seed${seed}"

  mkdir -p "${save_dir}"

  echo "[GPU ${gpu}] train_on=${train_on} test=${test_name} shot=${shot} seed=${seed}"
  echo "  ckpt=${model_dir}/epoch_15.pth"
  echo "  data=${test_path}"
  echo "  save=${save_dir}"

  CUDA_VISIBLE_DEVICES="${gpu}" python test.py \
    --dataset "${test_name}" \
    --test_data_path "${test_path}" \
    --seed "${seed}" \
    --k_shots "${shot}" \
    --checkpoint_path "${model_dir}/epoch_15.pth" \
    --save_path "${save_dir}" \
    --features_list "${features_list[@]}" \
    --image_size "${image_size}" \
    --batch_size "${batch_size}" \
    --n_ctx "${n_ctx}" \
    --vl_reduction "${vl_reduction}" \
    --pq_mid_dim "${pq_mid_dim}" \
    --eval_metrics I-AUROC I-AP I-F1max P-AUROC P-AP P-F1max \
    ${flags}
}

# ========= 生成任务 =========
tasks=()

# (A) trained on MVTec -> test on VisA
for shot in 0 1 2 4; do
  if [ "${shot}" -eq 0 ]; then seeds=(10); else seeds=(10 20 30); fi
  for seed in "${seeds[@]}"; do
    tasks+=("mvtec visa ${DATA_ROOT}/${VISA_DIR} ${shot} ${seed}")
  done
done

# (B) trained on VisA -> test on MVTec  （修复了作者脚本 copy-paste 错误）
for shot in 0 1 2 4; do
  if [ "${shot}" -eq 0 ]; then seeds=(10); else seeds=(10 20 30); fi
  for seed in "${seeds[@]}"; do
    tasks+=("visa mvtec ${DATA_ROOT}/${MVTEC_DIR} ${shot} ${seed}")
  done
done

# ========= 并行调度（最多 8 个并发） =========
idx=0
for t in "${tasks[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS}" ]; do
    sleep 0.5
  done

  gpu="${GPUS[$((idx % MAX_JOBS))]}"
  read -r train_on test_name test_path shot seed <<< "${t}"

  run_one "${gpu}" "${train_on}" "${test_name}" "${test_path}" "${shot}" "${seed}" &
  idx=$((idx+1))
done

wait
echo "All tests finished."
BASH

chmod +x scripts/test_adaptclip.sh