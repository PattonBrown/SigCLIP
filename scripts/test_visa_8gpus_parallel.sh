#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="/home/sixiang/anjieli/visa"
MODEL_ID="google/siglip-large-patch16-384"
CKPT="./sigclip_checkpoints/epoch_50.pth"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

GPUS=(0 1 2 3 4 5 6 7)

# ✅务必与 visa/meta.json 的 key 完全一致
CLASSES=(
  candle
  capsules
  cashew
  chewinggum
  fryum
  macaroni1
  macaroni2
  pcb1
  pcb2
  pcb3
  pcb4
  pipe_fryum
)

BASE_SAVE="./results/visa_siglip_large_epoch50"
BATCH=4
SIGMA=4
FUSION="average_mean"
NUM_WORKERS=4

# ✅只算 image-level
EVAL_METRICS=(I-AUROC I-AP I-F1max)

# ========= 可选：先 warmup 一次 HF cache，避免 8 进程抢锁“假死” =========
echo "[INFO] Warmup HuggingFace cache for ${MODEL_ID} ..."
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
from transformers import AutoModel, AutoTokenizer
mid="google/siglip-large-patch16-384"
AutoModel.from_pretrained(mid)
try:
    AutoTokenizer.from_pretrained(mid)
except Exception:
    pass
print("warmup ok")
PY

# ========= 进度显示工具 =========
_now_ts() { date +%s; }
_hms() {
  local T=$1
  printf "%02d:%02d:%02d" $((T/3600)) $(((T%3600)/60)) $((T%60))
}

_progress_print_loop() {
  local shot_dir="$1"
  local total="$2"
  local start_ts="$3"

  while true; do
    local done_cnt fail_cnt
    done_cnt=$(find "$shot_dir" -type f -name ".done" 2>/dev/null | wc -l | tr -d ' ')
    fail_cnt=$(find "$shot_dir" -type f -name ".fail" 2>/dev/null | wc -l | tr -d ' ')

    local now_ts elapsed
    now_ts=$(_now_ts)
    elapsed=$((now_ts - start_ts))

    local rate="0"
    local eta="--:--:--"
    if [[ "$done_cnt" -gt 0 ]]; then
      local remain est
      remain=$((total - done_cnt))
      est=$(( elapsed * remain / done_cnt ))
      eta=$(_hms "$est")
      rate=$(awk -v d="$done_cnt" -v e="$elapsed" 'BEGIN{ if(e>0) printf "%.3f", d/e; else printf "0"; }')
    fi

    printf "\r[PROGRESS] done=%d/%d fail=%d elapsed=%s rate=%s cls/s ETA=%s" \
      "$done_cnt" "$total" "$fail_cnt" "$(_hms $elapsed)" "$rate" "$eta"

    if [[ $((done_cnt + fail_cnt)) -ge "$total" ]]; then
      echo ""
      break
    fi
    sleep 2
  done
}

MAX_JOBS=0
_wait_slot() {
  if [[ "${MAX_JOBS}" -le 0 ]]; then
    return 0
  fi
  while true; do
    local running
    running=$(jobs -rp | wc -l | tr -d ' ')
    if [[ "${running}" -lt "${MAX_JOBS}" ]]; then
      break
    fi
    sleep 0.2
  done
}

run_one_job () {
  local gpu="$1"
  local K="$2"
  local cls="$3"
  local out_dir="$4"

  mkdir -p "${out_dir}"
  rm -f "${out_dir}/.done" "${out_dir}/.fail"

  {
    echo "MODEL_ID=${MODEL_ID}"
    echo "CKPT=${CKPT}"
    echo "shot=${K}"
    echo "class_name=${cls}"
    echo "batch=${BATCH}"
    echo "workers=${NUM_WORKERS}"
    echo "eval_metrics=${EVAL_METRICS[*]}"
    echo "start_time=$(date '+%F %T')"
  } > "${out_dir}/args.txt"

  echo "[START] shot=${K} class=${cls} gpu=${gpu}"

  if [[ "${K}" -eq 0 ]]; then
    (stdbuf -oL -eL env CUDA_VISIBLE_DEVICES="${gpu}" python test.py \
      --dataset visa \
      --test_data_path "${DATA_ROOT}" \
      --save_path "${out_dir}" \
      --pretrained_model "${MODEL_ID}" \
      --checkpoint_path "${CKPT}" \
      --k_shots 0 \
      --batch_size "${BATCH}" \
      --num_workers "${NUM_WORKERS}" \
      --sigma "${SIGMA}" \
      --fusion_type "${FUSION}" \
      --eval_metrics "${EVAL_METRICS[@]}" \
      --visual_learner --textual_learner \
      --class_name "${cls}") > "${out_dir}/stdout.txt" 2>&1
  else
    (stdbuf -oL -eL env CUDA_VISIBLE_DEVICES="${gpu}" python test.py \
      --dataset visa \
      --test_data_path "${DATA_ROOT}" \
      --save_path "${out_dir}" \
      --pretrained_model "${MODEL_ID}" \
      --checkpoint_path "${CKPT}" \
      --k_shots "${K}" \
      --batch_size "${BATCH}" \
      --num_workers "${NUM_WORKERS}" \
      --sigma "${SIGMA}" \
      --fusion_type "${FUSION}" \
      --eval_metrics "${EVAL_METRICS[@]}" \
      --visual_learner --textual_learner --pq_learner --pq_context \
      --class_name "${cls}") > "${out_dir}/stdout.txt" 2>&1
  fi

  local rc=$?
  if [[ "${rc}" -ne 0 ]] || grep -q "Traceback" "${out_dir}/stdout.txt"; then
    touch "${out_dir}/.fail"
    echo "[FAIL ] shot=${K} class=${cls} gpu=${gpu}  -> see ${out_dir}/stdout.txt"
  else
    touch "${out_dir}/.done"
    echo "[DONE ] shot=${K} class=${cls} gpu=${gpu}"
  fi
}

run_one_shot () {
  local K=$1
  local SAVE_DIR="${BASE_SAVE}_shot${K}"
  mkdir -p "${SAVE_DIR}"

  local total=${#CLASSES[@]}
  local start_ts=$(_now_ts)

  echo "============================================================"
  echo "[INFO] Running shot=${K} => ${SAVE_DIR}  (total classes=${total})"
  echo "============================================================"

  _progress_print_loop "${SAVE_DIR}" "${total}" "${start_ts}" &
  local prog_pid=$!

  for gi in "${!GPUS[@]}"; do
    local gpu="${GPUS[$gi]}"
    (
      for (( idx=gi; idx<${#CLASSES[@]}; idx+=${#GPUS[@]} )); do
        local cls="${CLASSES[$idx]}"
        local out_dir="${SAVE_DIR}/${cls}"

        _wait_slot
        run_one_job "${gpu}" "${K}" "${cls}" "${out_dir}"
      done
    ) &
  done

  wait || true
  wait "${prog_pid}" || true

  local done_cnt fail_cnt
  done_cnt=$(find "$SAVE_DIR" -type f -name ".done" 2>/dev/null | wc -l | tr -d ' ')
  fail_cnt=$(find "$SAVE_DIR" -type f -name ".fail" 2>/dev/null | wc -l | tr -d ' ')
  local elapsed=$(( $(_now_ts) - start_ts ))

  echo "[INFO] shot=${K} finished: done=${done_cnt}/${total}, fail=${fail_cnt}, elapsed=$(_hms $elapsed)"

  if [[ "${fail_cnt}" -gt 0 ]]; then
    echo "[WARN] Failed classes for shot=${K}:"
    find "${SAVE_DIR}" -type f -name ".fail" -printf "%h\n" | sed 's#.*/##' | sort -u | sed 's/^/  - /'
  fi
}

for K in 0 1 2 3 4; do
  run_one_shot "${K}"
done

echo "[DONE] All shots finished under: ${BASE_SAVE}_shot*"
