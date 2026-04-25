#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_NAME="${RUN_NAME:-polyany2any_shared_polyone5m_no_reptranslate_from_p1m_ddp_4gpu}"
OUTPUT_DIR="${OUTPUT_DIR:-shared/outputs/train/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-shared/outputs/logs}"
PORT="${PORT:-7860}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

{
  echo "[$(date -Is)] starting shared 5M training"
  BATCH_SIZE="${BATCH_SIZE:-192}" \
  RUN_NAME="${RUN_NAME}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  ./shared/run_polyone_5m_shared_ddp_4gpu.sh --wandb-mode "${WANDB_MODE:-online}"
  echo "[$(date -Is)] training completed; starting shared webapp on port ${PORT}"
  POLY_ANY2ANY_CHECKPOINT="${OUTPUT_DIR}/best.pt" PORT="${PORT}" python3 shared/serve_shared_webapp.py
} 2>&1 | tee -a "${LOG_DIR}/${RUN_NAME}.log"
