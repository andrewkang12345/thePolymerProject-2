# Polymer Evaluation Release (Leakage / Forward / Backward)

This document describes the curated evaluation package added on top of the base repository.

## Scope

This package focuses on evaluation-side assets only:

1. leakage-safe OPC split construction,
2. RF oracle training/inference for forward and inverse evaluation,
3. forward comparison across Ours / RF / polyNC / Gemini,
4. backward comparison across Oracle-guided search / Ours / Gemini.

Large caches, cluster logs, and unrelated training artifacts are intentionally excluded.

## Included Components

- `opc_leakage_and_split.py`, `leakage_config_subset_5m.json`
- `opc_leakage_outputs_5m/` (split outputs + overlap report)
- `RF/`:
  - `rf_fingerprint_oracle_train.py`, `rf_fingerprint_oracle_predict.py`
  - oracle-guided baseline scripts and k-sweep outputs
  - trained oracle outputs under `RF/rf_oracle/`
  - `RF/rf_oracle/models/rf_FFV.joblib` is excluded from GitHub (file-size limit)
- `scripts/`:
  - `forward_methods_compare.py`
  - `backward_methods_compare.py`
  - `diagnose_forward_density.py`
  - `run_polync_infer.py`
  - `validate_tg_polync_vs_rf.py`
- `forward_eval_comparison/` (final forward tables/plots + density diagnosis)
- `backward_eval_comparison/` (final backward tables/plots including Gemini-integrated v3)
- `gemini/` baseline scripts and summarized outputs

## Forward Density Note

- Detailed write-up for the updated domain-shift check (OPC vs `polyone/subset_5M`):
  - [`forward_eval_comparison/density_domain_shift_analysis.md`](forward_eval_comparison/density_domain_shift_analysis.md)

## Quick Reproduction

1. Leakage split:
   - `python opc_leakage_and_split.py --config leakage_config_subset_5m.json`
2. RF oracle:
   - `python RF/rf_fingerprint_oracle_train.py --train_csv opc_leakage_outputs_5m/opc_oracle_train.csv --val_csv opc_leakage_outputs_5m/opc_oracle_val.csv --out_dir RF/rf_oracle --targets Tg FFV Tc Density Rg`
   - `python RF/rf_fingerprint_oracle_predict.py --model_dir RF/rf_oracle/models --in_csv opc_leakage_outputs_5m/opc_eval.csv --out_csv RF/rf_oracle/preds_opc_eval.csv --metrics_json RF/rf_oracle/metrics_opc_eval.json`
3. Forward comparison:
   - `python scripts/forward_methods_compare.py`
   - `python scripts/diagnose_forward_density.py`
4. Backward comparison:
   - Gemini scoring:
     - `python gemini/gemini_inverse_oracle_score.py --gemini_results_csv gemini/gemini_inverse_ours92_nr4_m31flite/results.csv --out_dir gemini/gemini_inverse_ours92_nr4_m31flite/oracle_best_of_k`
   - Final aggregation:
     - `python scripts/backward_methods_compare.py`

## External Baselines

- polyNC is treated as an external baseline.
- Upstream polyNC repository:
  - <https://github.com/HKQiu/Unified_ML4Polymers>

## Minimal Dependencies

- `pandas`, `numpy`, `scikit-learn`, `joblib`
- `rdkit`, `pyarrow`
- `matplotlib`, `tqdm`
