#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN_NAME="${RUN_NAME:-polyany2any_shared_polyone5m_cached_no_reptranslate_ddp_4gpu}"
CACHE_DIR="${CACHE_DIR:-shared/cache/polyone5m_tensor_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-shared/outputs/train/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-shared/outputs/logs}"
PORT="${PORT:-7860}"

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"

{
  if [ ! -f "${CACHE_DIR}/manifest.json" ]; then
    echo "[$(date -Is)] building tensor cache at ${CACHE_DIR}"
    python3 shared/build_polyone_tensor_cache.py \
      --output-dir "${CACHE_DIR}" \
      --max-records "${MAX_RECORDS:-5000000}" \
      --shard-size "${SHARD_SIZE:-50000}"
  else
    echo "[$(date -Is)] using existing tensor cache at ${CACHE_DIR}"
  fi
  echo "[$(date -Is)] starting cached shared training"
  RUN_NAME="${RUN_NAME}" CACHE_DIR="${CACHE_DIR}" OUTPUT_DIR="${OUTPUT_DIR}" \
    ./shared/run_polyone_5m_cached_shared_ddp_4gpu.sh
  echo "[$(date -Is)] cached training completed; starting shared webapp on port ${PORT}"
  tmux kill-session -t poly_any2any_old_webapp 2>/dev/null || true
  POLY_ANY2ANY_CHECKPOINT="${OUTPUT_DIR}/best.pt" PORT="${PORT}" python3 shared/serve_shared_webapp.py
} 2>&1 | tee -a "${LOG_DIR}/${RUN_NAME}.log"
