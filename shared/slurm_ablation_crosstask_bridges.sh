#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH -t 12:00:00
#SBATCH --gpus=v100-16:1
#SBATCH -J poly-crosstask-D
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

# Activate environment
module load anaconda3/2024.10-1
CONDA_ENV="${PROJECT}/polymer/envs/poly_torch"
if [[ -d "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

echo "Python: $(which python3)"
python3 --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Starting ablation D (T5-anchored + gen2pred + pred2gen) at $(date)"

CACHE_DIR="${REPO_ROOT}/shared/cache/polyone5m_tensor_v1"
PRETRAINED="${PROJECT}/polymer/p1m_pretrain_experiments/outputs/polyone1m_dual_correctdeepchem_deep_selfiesmlm_vw1_tw1/latest.pt"

python3 shared/train_ablation_crosstask.py \
  --run-name "crosstask_t5anchor_D" \
  --output-dir "shared/outputs/ablation_crosstask/D" \
  --cache-dir "${CACHE_DIR}" \
  --pretrained-checkpoint "${PRETRAINED}" \
  --batch-size "${BATCH_SIZE:-48}" \
  --steps "${STEPS:-20000}" \
  --eval-every "${EVAL_EVERY:-500}" \
  --save-every "${SAVE_EVERY:-500}" \
  --learning-rate "${LEARNING_RATE:-2e-5}" \
  --scratch-variant "${SCRATCH_VARIANT:-deep}" \
  --consistency-every-n-steps "${CONSISTENCY_EVERY:-4}" \
  --consistency-subsample "${CONSISTENCY_SUBSAMPLE:-4}" \
  --gen2pred-weight "${GEN2PRED_WEIGHT:-0.1}" \
  --pred2gen-weight "${PRED2GEN_WEIGHT:-0.1}" \
  --num-workers "${NUM_WORKERS:-4}" \
  --wandb-mode "${WANDB_MODE:-offline}" \
  --wandb-project poly-any2any-ablation

echo "Ablation D finished at $(date)"
