# Polymer Evaluation Release (Leakage / Forward / Backward)

This repository snapshot contains the evaluation-side code and outputs used for:

1. leakage-safe OPC split construction,
2. RF oracle (train/predict) for forward and inverse evaluation,
3. forward comparison across methods (Ours / RF / polyNC / Gemini),
4. backward comparison across methods (Oracle-guided search / Ours / Gemini).

It intentionally excludes large caches, cluster logs, and unrelated training artifacts.

## Included Components

- `opc_leakage_and_split.py`, `leakage_config_subset_5m.json`
  - Build leakage-filtered OPC splits and overlap report.
- `opc_leakage_outputs_5m/`
  - Split outputs and overlap report used by all downstream evaluations.
- `RF/`
  - `rf_fingerprint_oracle_train.py`, `rf_fingerprint_oracle_predict.py`
  - Oracle-guided baseline scripts and k-sweep outputs
  - Trained RF oracle outputs under `RF/rf_oracle/`
  - Note: `RF/rf_oracle/models/rf_FFV.joblib` is excluded from GitHub because it exceeds the 100MB file limit.
- `scripts/`
  - `forward_methods_compare.py`
  - `backward_methods_compare.py`
  - `diagnose_forward_density.py`
  - `run_polync_infer.py`
  - `validate_tg_polync_vs_rf.py`
- `forward_eval_comparison/`
  - Final forward metrics/tables/plots and density diagnosis outputs.
- `backward_eval_comparison/`
  - Final backward metrics/tables/plots (including Gemini-integrated v3 files).
- `gemini/`
  - Gemini baseline scripts and summarized outputs for forward/backward comparison.

## Quick Reproduction Order

1. **Leakage split**
   - Run:
     - `python opc_leakage_and_split.py --config leakage_config_subset_5m.json`
   - Outputs written to `opc_leakage_outputs_5m/`.

2. **RF oracle**
   - Train:
     - `python RF/rf_fingerprint_oracle_train.py --train_csv opc_leakage_outputs_5m/opc_oracle_train.csv --val_csv opc_leakage_outputs_5m/opc_oracle_val.csv --out_dir RF/rf_oracle --targets Tg FFV Tc Density Rg`
   - Predict on eval:
     - `python RF/rf_fingerprint_oracle_predict.py --model_dir RF/rf_oracle/models --in_csv opc_leakage_outputs_5m/opc_eval.csv --out_csv RF/rf_oracle/preds_opc_eval.csv --metrics_json RF/rf_oracle/metrics_opc_eval.json`
   - If you need the missing FFV model binary, re-run training to regenerate it in `RF/rf_oracle/models/`.

3. **Forward comparison**
   - Run:
     - `python scripts/forward_methods_compare.py`
   - Diagnostic:
     - `python scripts/diagnose_forward_density.py`
   - Outputs in `forward_eval_comparison/`.

4. **Backward comparison**
   - Oracle-guided k-sweep outputs are under:
     - `RF/oracle_guided_search_k_sweep/k_sweep_ours92_seed42_manual/`
   - Gemini inverse scoring:
     - `python gemini/gemini_inverse_oracle_score.py --gemini_results_csv gemini/gemini_inverse_ours92_nr4_m31flite/results.csv --out_dir gemini/gemini_inverse_ours92_nr4_m31flite/oracle_best_of_k`
   - Final aggregation and plotting:
     - `python scripts/backward_methods_compare.py`
   - Outputs in `backward_eval_comparison/`.

## Notes on External Baselines

- **polyNC** is treated as an external baseline.
- This release includes only wrapper/analysis code and result tables needed for comparison.
- For the original polyNC implementation, use the upstream project repository:
  - <https://github.com/HKQiu/Unified_ML4Polymers>

## Environment

Recommended Python environment includes at least:

- `pandas`, `numpy`, `scikit-learn`, `joblib`
- `rdkit`, `pyarrow`
- `matplotlib`, `tqdm`

## Exclusions by Design

Not included in this release:

- cluster/runtime logs (e.g., `slurm_log/`)
- Python cache folders (e.g., `__pycache__/`)
- large regenerable caches/pools (e.g., `RF/pool_cache/`)
- main model training/evaluation code already maintained in:
  - <https://github.com/andrewkang12345/thePolymerProject-2>
