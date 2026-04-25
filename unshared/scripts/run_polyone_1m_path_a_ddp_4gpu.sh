#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
P1M_PRETRAIN_ROOT="${P1M_PRETRAIN_ROOT:-$(cd "${REPO_ROOT}/../p1m_pretrain_experiments" 2>/dev/null && pwd)}"
P1M_PRETRAIN_ROOT="${P1M_PRETRAIN_ROOT:-${P1M_PRETRAIN_ROOT}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

RUN_NAME="${RUN_NAME:-polyany2any_polyone1m_path_a_from_p1m_ddp_4gpu}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train/${RUN_NAME}}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-${P1M_PRETRAIN_ROOT}/outputs/polyone1m_dual_correctdeepchem_deep_selfiesmlm_vw1_tw1/latest.pt}"

torchrun --standalone --nproc_per_node=4 scripts/train_polyone_1m_path_a.py \
  --run-name "${RUN_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --pretrained-checkpoint "${PRETRAINED_CHECKPOINT}" \
  --max-records "${MAX_RECORDS:-1000000}" \
  --val-size "${VAL_SIZE:-2048}" \
  --batch-size "${BATCH_SIZE:-192}" \
  --eval-every "${EVAL_EVERY:-250}" \
  --save-every "${SAVE_EVERY:-250}" \
  --learning-rate "${LEARNING_RATE:-2e-5}" \
  --scratch-variant "${SCRATCH_VARIANT:-deep}" \
  "$@"
