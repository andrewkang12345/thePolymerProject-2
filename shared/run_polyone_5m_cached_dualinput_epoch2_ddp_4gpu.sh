#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
P1M_PRETRAIN_ROOT="${P1M_PRETRAIN_ROOT:-$(cd "${REPO_ROOT}/../p1m_pretrain_experiments" 2>/dev/null && pwd)}"
P1M_PRETRAIN_ROOT="${P1M_PRETRAIN_ROOT:-${P1M_PRETRAIN_ROOT}}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

RUN_NAME="${RUN_NAME:-polyany2any_shared_polyone5m_cached_dualinput_epoch2_ddp_4gpu_bs128}"
OUTPUT_DIR="${OUTPUT_DIR:-shared/outputs/train/${RUN_NAME}}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-${P1M_PRETRAIN_ROOT}/outputs/polyone1m_dual_correctdeepchem_deep_selfiesmlm_vw1_tw1/latest.pt}"
CACHE_DIR="${CACHE_DIR:-shared/cache/polyone5m_tensor_v1}"
RESUME_FROM="${RESUME_FROM:-shared/outputs/train/polyany2any_shared_polyone5m_cached_no_reptranslate_ddp_4gpu_bs128/latest.pt}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORLD_SIZE=4
STEPS_PER_EPOCH="$(python3 - <<'PY' "$CACHE_DIR" "$BATCH_SIZE" "$WORLD_SIZE"
import json
import math
import sys
from pathlib import Path

cache_dir = Path(sys.argv[1])
batch_size = int(sys.argv[2])
world_size = int(sys.argv[3])
manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
num_records = int(manifest["num_records"])
print(math.ceil(num_records / (batch_size * world_size)))
PY
)"
RESUME_STEP="$(python3 - <<'PY' "$RESUME_FROM"
import sys
import torch

payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
metrics = payload.get("metrics", {})
step = 0
if isinstance(metrics, dict) and metrics.get("step") is not None:
    step = int(metrics["step"])
elif payload.get("step") is not None:
    step = int(payload["step"])
print(step)
PY
)"
TARGET_STEPS="${STEPS:-$((RESUME_STEP + STEPS_PER_EPOCH))}"

printf 'Resuming from step %s; running to step %s (%s additional steps)\n' \
  "$RESUME_STEP" "$TARGET_STEPS" "$((TARGET_STEPS - RESUME_STEP))"

torchrun --standalone --nproc_per_node=4 shared/train_polyone_5m_cached_shared.py \
  --run-name "${RUN_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --pretrained-checkpoint "${PRETRAINED_CHECKPOINT}" \
  --resume-from "${RESUME_FROM}" \
  --batch-size "${BATCH_SIZE}" \
  --steps "${TARGET_STEPS}" \
  --eval-every "${EVAL_EVERY:-500}" \
  --save-every "${SAVE_EVERY:-500}" \
  --learning-rate "${LEARNING_RATE:-2e-5}" \
  --scratch-variant "${SCRATCH_VARIANT:-deep}" \
  --fusion-layers "${FUSION_LAYERS:-2}" \
  --property-dropout "${PROPERTY_DROPOUT:-0.15}" \
  --partial-structure-mask-probability "${PARTIAL_STRUCTURE_MASK_PROBABILITY:-0.15}" \
  --struct-to-prop-fraction "${STRUCT_TO_PROP_FRACTION:-0.5}" \
  --prop-to-struct-fraction "${PROP_TO_STRUCT_FRACTION:-0.25}" \
  --partial-to-struct-fraction "${PARTIAL_TO_STRUCT_FRACTION:-0.25}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --wandb-mode "${WANDB_MODE:-online}" \
  "$@"
