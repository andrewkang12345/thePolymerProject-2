#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_NAME="${RUN_NAME:-polyany2any_shared_polyone5m_cached_dualinput_epoch2_ddp_4gpu_bs128}"
OUTPUT_DIR="${OUTPUT_DIR:-shared/outputs/train/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-shared/outputs/logs}"
WEBAPP_LINK="${WEBAPP_LINK:-shared/outputs/train/poly_any2any_webapp_latest.pt}"

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"

{
  echo "[$(date -Is)] starting cached dual-input resume training"
  RUN_NAME="${RUN_NAME}" OUTPUT_DIR="${OUTPUT_DIR}" bash ./shared/run_polyone_5m_cached_dualinput_epoch2_ddp_4gpu.sh
  echo "[$(date -Is)] training completed; updating ${WEBAPP_LINK}"
  ln -sfn "$(realpath "${OUTPUT_DIR}/best.pt")" "${WEBAPP_LINK}"
  echo "[$(date -Is)] webapp checkpoint link now points to $(realpath "${WEBAPP_LINK}")"
} 2>&1 | tee -a "${LOG_DIR}/${RUN_NAME}.log"
