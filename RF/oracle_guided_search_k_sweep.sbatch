#!/bin/bash
#SBATCH -J og_k_sweep
#SBATCH -p RM-shared
#SBATCH -A cis260099p
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
# SBATCH mem-per-core on RM-shared: <= ~2000M per allocated CPU (see rf_fingerprint_oracle_train.sbatch).
#SBATCH --mem=30G
#SBATCH --time=24:00:00
#SBATCH -o /ocean/projects/cis260099p/smin1/slurm_log/oracle_guided_search_k_sweep_%j.out
#SBATCH -e /ocean/projects/cis260099p/smin1/slurm_log/oracle_guided_search_k_sweep_%j.err

# Oracle-guided search: fixed 500k pool cache (CSV), sweep K in one job (sequential).
# Output layout:
#   RF/oracle_guided_search_k_sweep/<RUN_ID>/CONFIG.json
#   RF/oracle_guided_search_k_sweep/<RUN_ID>/K008/results.csv ...
#   RF/oracle_guided_search_k_sweep/<RUN_ID>/INDEX.tsv

set -euo pipefail

ROOT="/ocean/projects/cis260099p/smin1"
mkdir -p "${ROOT}/slurm_log"

ENV_PY="${ROOT}/.conda/envs/opc-leak/bin/python"
SCRIPT="${ROOT}/RF/oracle_guided_search_opc_parquet.py"

if [[ ! -x "${ENV_PY}" ]]; then
  echo "[ERROR] Missing ${ENV_PY}"
  exit 1
fi
if [[ ! -f "${SCRIPT}" ]]; then
  echo "[ERROR] Missing ${SCRIPT}"
  exit 1
fi

POOL_CACHE="${ROOT}/RF/pool_cache/oracle_guided_search_pool500k.csv"
if [[ ! -f "${POOL_CACHE}" ]]; then
  echo "[ERROR] Pool cache not found: ${POOL_CACHE}"
  exit 1
fi

RUN_ID="k_sweep_seed42_$(date +%Y%m%d)_j${SLURM_JOB_ID:-manual}"
SWEEP_ROOT="${ROOT}/RF/oracle_guided_search_k_sweep/${RUN_ID}"
mkdir -p "${SWEEP_ROOT}"

KS=(4 8 16 32 64 128 256 512)

echo "[INFO] RUN_ID=${RUN_ID}"
echo "[INFO] SWEEP_ROOT=${SWEEP_ROOT}"
echo "[INFO] K values: ${KS[*]}"

"${ENV_PY}" - <<PY
import json
from pathlib import Path
from datetime import datetime, timezone

root = Path("${ROOT}")
cfg = {
    "run_id": "${RUN_ID}",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "slurm_job_id": "${SLURM_JOB_ID}",
    "seed": 42,
    "python": str(root / ".conda/envs/opc-leak/bin/python"),
    "script": str(root / "RF/oracle_guided_search_opc_parquet.py"),
    "targets_csv": str(root / "opc_leakage_outputs_5m/opc_eval.csv"),
    "model_dir": str(root / "RF/rf_oracle/models"),
    "library_parquet_dir": str(root / "polyone/oracle_guided_search_lib_5m/filtered_parquet_5m"),
    "pool_cache_csv": str(root / "RF/pool_cache/oracle_guided_search_pool500k.csv"),
    "pool_size": 500_000,
    "min_props": 2,
    "normalize": False,
    "K_values": [4, 8, 16, 32, 64, 128, 256, 512],
    "oversample_factor_default": 8,
    "max_resample_rounds_default": 10,
    "notes": "Pool CSV must exist before run; each K writes KNNN/results.csv and summary.json",
}
Path(r"${SWEEP_ROOT}").joinpath("CONFIG.json").write_text(json.dumps(cfg, indent=2))
PY

echo "[INFO] Wrote ${SWEEP_ROOT}/CONFIG.json"

for K in "${KS[@]}"; do
  KDIR=$(printf 'K%03d' "${K}")
  OUT="${SWEEP_ROOT}/${KDIR}"
  mkdir -p "${OUT}"
  echo "[INFO] === K=${K} -> ${OUT} ==="
  "${ENV_PY}" "${SCRIPT}" \
    --K "${K}" \
    --seed 42 \
    --pool_size 500000 \
    --pool_cache_csv "${POOL_CACHE}" \
    --out_dir "${OUT}"
done

"${ENV_PY}" - <<PY
import csv
import json
from pathlib import Path

sweep = Path(r"${SWEEP_ROOT}")
rows = []
for d in sorted(sweep.glob("K*/")):
    if not d.is_dir():
        continue
    summ_path = d / "summary.json"
    if not summ_path.exists():
        continue
    s = json.loads(summ_path.read_text())
    k = int(d.name[1:])
    rows.append(
        {
            "K": k,
            "subdir": d.name,
            "results_csv": str((d / "results.csv").resolve()),
            "n_targets_scored": s.get("n_targets_scored"),
            "n_targets_skipped_no_valid": s.get("n_targets_skipped_no_valid"),
            "distance_mean": s.get("distance_mean"),
            "distance_median": s.get("distance_median"),
            "uniqueness": s.get("uniqueness"),
        }
    )

index_path = sweep / "INDEX.tsv"
with index_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [], delimiter="\t")
    if rows:
        w.writeheader()
        w.writerows(rows)

print(f"[OK] Wrote {index_path} ({len(rows)} rows)")
PY

echo "[DONE] Sweep root: ${SWEEP_ROOT}"
