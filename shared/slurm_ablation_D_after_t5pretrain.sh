#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 12:00:00
#SBATCH --gpus=v100-16:1
#SBATCH -J poly-crosstask-D-t5pt
#SBATCH -o slurm-%x-%j.out

set -euo pipefail

if [[ -z "${PROJECT:-}" ]]; then
  echo "PROJECT is not set; must run on Bridges-2." >&2
  exit 1
fi

REPO_ROOT="${PROJECT}/polymer/poly_any2any"
cd "${REPO_ROOT}"

P1M_SRC="${PROJECT}/polymer/p1m_pretrain_experiments/src"
export PYTHONPATH="${P1M_SRC}:${REPO_ROOT}/src:${REPO_ROOT}/shared:${PYTHONPATH:-}"

module load anaconda3/2024.10-1
CONDA_ENV="${PROJECT}/polymer/envs/poly_torch"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

echo "Python: $(which python3)"
python3 --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Starting D-t5pretrain (T5-anchored + gen2pred + pred2gen, T5-pretrained backbone) at $(date)"

CACHE_DIR="${REPO_ROOT}/shared/cache/polyone5m_tensor_v1"
# New T5-pretrained backbone from pi1m pretraining job 40259427
PRETRAINED="${PROJECT}/polymer/p1m_pretrain_experiments/outputs/dual_correctdeepchem_pselfies_shared_deep_selfiest5spaninf_vw1_tw1_e2/best.pt"

# Fall back to latest.pt if best.pt doesn't exist
if [[ ! -f "${PRETRAINED}" ]]; then
  ALT="${PROJECT}/polymer/p1m_pretrain_experiments/outputs/dual_correctdeepchem_pselfies_shared_deep_selfiest5spaninf_vw1_tw1_e2/latest.pt"
  if [[ -f "${ALT}" ]]; then
    PRETRAINED="${ALT}"
  else
    echo "ERROR: Could not find T5-pretrained checkpoint." >&2
    ls -lh "${PROJECT}/polymer/p1m_pretrain_experiments/outputs/dual_correctdeepchem_pselfies_shared_deep_selfiest5spaninf_vw1_tw1_e2/" 2>&1 || true
    exit 1
  fi
fi
echo "Using pretrained checkpoint: ${PRETRAINED}"

python3 shared/train_ablation_crosstask.py \
  --run-name "crosstask_t5anchor_D_t5pretrain" \
  --output-dir "shared/outputs/ablation_crosstask/D_t5pretrain" \
  --cache-dir "${CACHE_DIR}" \
  --pretrained-checkpoint "${PRETRAINED}" \
  --batch-size "${BATCH_SIZE:-48}" \
  --steps "${STEPS:-20000}" \
  --eval-every "${EVAL_EVERY:-500}" \
  --save-every "${SAVE_EVERY:-500}" \
  --learning-rate "${LEARNING_RATE:-2e-5}" \
  --scratch-variant "${SCRATCH_VARIANT:-deep}" \
  --partial-structure-mask-probability "${PARTIAL_MASK_PROB:-0.15}" \
  --consistency-every-n-steps "${CONSISTENCY_EVERY:-4}" \
  --consistency-subsample "${CONSISTENCY_SUBSAMPLE:-4}" \
  --gen2pred-weight "${GEN2PRED_WEIGHT:-0.1}" \
  --pred2gen-weight "${PRED2GEN_WEIGHT:-0.1}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --wandb-mode "${WANDB_MODE:-offline}" \
  --wandb-project poly-any2any-ablation

echo "D-t5pretrain finished at $(date)"
