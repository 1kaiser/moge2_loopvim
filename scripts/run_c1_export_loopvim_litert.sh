#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/kaiser/projects/loopvim-litert"
C1_HOST="${C1_HOST:-c1}"
REMOTE_ROOT="/data2/kaiser/loopvim_litert"
C1_PYTHON="/home/kaiser/.conda/envs/num_python/bin/python"
THREADS="${C1_THREADS:-16}"
STEP_PREC="${STEP_PREC:-int8}"
FORCE_EXTRACT="${FORCE_EXTRACT:-0}"
FORCE_EXPORT="${FORCE_EXPORT:-0}"

CKPT_LOCAL="/home/kaiser/checkpoints/loopvim/loopvim-stage4-conv-final/model.safetensors"
SESSION2_RAW_DIR="/home/kaiser/site_work/moge3_thermal_captures_20261208/data/raw"
SAMPLE_16_TS=(
  1796718566210 1796718570263 1796718575889 1796718578161
  1796718583097 1796718588589 1796718594320 1796718597916
  1796718607455 1796718615518 1796718622189 1796718624801
  1796718627921 1796718631186 1796718632236 1796718635118
)

echo "[C1 Export] Syncing LoopViM exporter, source, checkpoint, and 16 Session 2 frames to ${C1_HOST}:${REMOTE_ROOT}..."
ssh "${C1_HOST}" "mkdir -p ${REMOTE_ROOT}/{export,LoopViM/src,sample_frames,checkpoints,models,outputs,bridge,tmp}"
rsync -avz "${PROJECT_DIR}/export/export_loopvim_litert.py" "${C1_HOST}:${REMOTE_ROOT}/export/"
rsync -avz --delete "${PROJECT_DIR}/third_party/LoopViM/src/" "${C1_HOST}:${REMOTE_ROOT}/LoopViM/src/"
rsync -avz --size-only "${CKPT_LOCAL}" "${C1_HOST}:${REMOTE_ROOT}/checkpoints/model.safetensors"

SAMPLE_FILES=()
for ts in "${SAMPLE_16_TS[@]}"; do
  SAMPLE_FILES+=("${SESSION2_RAW_DIR}/moge_rgb_${ts}.png")
done
rsync -avz --size-only "${SAMPLE_FILES[@]}" "${C1_HOST}:${REMOTE_ROOT}/sample_frames/"

echo "[C1 Export] Running PyTorch extract -> 5x LiteRT shard export (STEP_PREC=${STEP_PREC}, auto FP16 fallback) -> Gate 3 E2E eval..."
RC=0
ssh "${C1_HOST}" bash -s -- "${REMOTE_ROOT}" "${C1_PYTHON}" "${THREADS}" "${STEP_PREC}" "${FORCE_EXTRACT}" "${FORCE_EXPORT}" <<'REMOTE_EOF' || RC=$?
set -euo pipefail
REMOTE_ROOT="$1"
C1_PYTHON="$2"
THREADS="$3"
STEP_PREC="$4"
FORCE_EXTRACT="$5"
FORCE_EXPORT="$6"

export PYTHONPATH="${REMOTE_ROOT}/LoopViM/src"
export PROJECT_DIR="${REMOTE_ROOT}"
export MODELS_DIR="${REMOTE_ROOT}/models"
export OUTPUT_DIR="${REMOTE_ROOT}/outputs"
export TMPDIR="${REMOTE_ROOT}/tmp"
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export TORCH_NUM_THREADS="${THREADS}"

if [ "${FORCE_EXTRACT}" != "1" ] && [ -f "${REMOTE_ROOT}/bridge/meta.json" ] && [ -f "${REMOTE_ROOT}/bridge/step_16.npz" ] && [ -f "${REMOTE_ROOT}/models/loopvim_host_params.json" ]; then
  echo "[C1] Step A: reusing existing extracted bridge refs/weights under ${REMOTE_ROOT}/bridge"
else
  echo "[C1] Step A: extract_pt on ${THREADS} threads..."
  "${C1_PYTHON}" -u "${REMOTE_ROOT}/export/export_loopvim_litert.py" \
    --phase extract_pt \
    --ckpt "${REMOTE_ROOT}/checkpoints/model.safetensors" \
    --sample-dir "${REMOTE_ROOT}/sample_frames" \
    --bridge-dir "${REMOTE_ROOT}/bridge" \
    --models-dir "${REMOTE_ROOT}/models" \
    --output-dir "${REMOTE_ROOT}/outputs" \
    --steps4 16 \
    --steps16 24
fi

export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=2

shard_file() {
  case "$1" in
    encoder) echo "loopvim_encoder_378x504_int8.tflite" ;;
    step_4) echo "loopvim_step_4x378x504_${STEP_PREC}.tflite" ;;
    step_16) echo "loopvim_step_16x378x504_${STEP_PREC}.tflite" ;;
    ray_head) echo "loopvim_ray_head_378x504_fp16.tflite" ;;
    depth_head) echo "loopvim_depth_head_378x504_fp16.tflite" ;;
  esac
}

report_name() {
  case "$1" in
    step_4) echo "report_step_4_${STEP_PREC}.json" ;;
    step_16) echo "report_step_16_${STEP_PREC}.json" ;;
    *) echo "report_${1}.json" ;;
  esac
}

for SHARD in encoder step_4 step_16 ray_head depth_head; do
  TARGET_FILE="${REMOTE_ROOT}/models/$(shard_file "${SHARD}")"
  REP_FILE="${REMOTE_ROOT}/bridge/$(report_name "${SHARD}")"
  if [ "${FORCE_EXPORT}" != "1" ] && [ -f "${TARGET_FILE}" ] && [ -f "${REP_FILE}" ]; then
    echo "[C1] Step B: reusing existing ${SHARD} ($(basename "${TARGET_FILE}"))"
  else
    echo "[C1] Step B: export_one --shard ${SHARD} (step_prec=${STEP_PREC})..."
    "${C1_PYTHON}" -u "${REMOTE_ROOT}/export/export_loopvim_litert.py" \
      --phase export_one \
      --shard "${SHARD}" \
      --bridge-dir "${REMOTE_ROOT}/bridge" \
      --models-dir "${REMOTE_ROOT}/models" \
      --output-dir "${REMOTE_ROOT}/outputs" \
      --step-precision "${STEP_PREC}"
  fi
done

echo "[C1] Step C: eval_e2e (Gate 3, S=4 R=16 & S=16 R=24, auto FP16 fallback) on LITERT_THREADS=${THREADS}..."
LITERT_THREADS="${THREADS}" "${C1_PYTHON}" -u "${REMOTE_ROOT}/export/export_loopvim_litert.py" \
  --phase eval_e2e \
  --bridge-dir "${REMOTE_ROOT}/bridge" \
  --models-dir "${REMOTE_ROOT}/models" \
  --output-dir "${REMOTE_ROOT}/outputs" \
  --step-precision "${STEP_PREC}" \
  --steps4 16 \
  --steps16 24 \
  --auto-fp16-fallback

ls -lh "${REMOTE_ROOT}/models"
REMOTE_EOF

echo "[C1 Export] Syncing models and export report back to L1..."
mkdir -p "${PROJECT_DIR}/models" "${PROJECT_DIR}/outputs"
rsync -avz "${C1_HOST}:${REMOTE_ROOT}/models/" "${PROJECT_DIR}/models/" || true
rsync -avz "${C1_HOST}:${REMOTE_ROOT}/outputs/loopvim_export_report.json" "${PROJECT_DIR}/outputs/" || true
if [ "${RC}" -ne 0 ]; then
  echo "[C1 Export] Remote run exited with code ${RC}!"
  exit "${RC}"
fi
echo "[C1 Export] Complete!"
