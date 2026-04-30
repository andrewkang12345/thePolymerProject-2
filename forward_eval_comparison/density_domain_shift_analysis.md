# Forward Density Diagnosis: OPC vs polyone/subset_5M

This note summarizes the updated diagnosis for poor density performance of the **Ours** forward model, using a distribution comparison between **OPC eval** and **polyone/subset_5M** (instead of OPC train vs eval).

## What was compared

- **OPC target distribution**: `opc_leakage_outputs_5m/opc_eval.csv` (`Density`)
- **polyone source-like distribution**: `polyone/subset_5M/*.parquet` (`rho`)
- **Model predictions on OPC eval**:
  - Ours: `ours/opc_eval_latest5m_struct_to_prop_predictions.csv` (`pred_Density`)
  - RF oracle baseline: `RF/rf_oracle/preds_opc_eval.csv` (`pred_Density`)

The script used is:

- `thePolymerProject-2_public_release/scripts/diagnose_forward_density.py`

Generated outputs:

- `density_diagnosis.json`
- `density_pred_scatter_ours_vs_rf.png`

## Key quantitative results

From `density_diagnosis.json`:

- OPC eval density mean: **0.9975**
- polyone/subset_5M rho mean: **1.2967**
- Mean shift (polyone - OPC): **+0.2991**
- Std ratio (polyone / OPC): **0.7702**

Prediction means on OPC eval:

- Ours predicted density mean: **1.2520**
- RF predicted density mean: **0.9884**

Density metrics on OPC eval:

- Ours (raw): MAE **0.2653**, RMSE **0.2868**, R2 **-3.8525**
- Ours (/1000): MAE **0.9963**, RMSE **1.0048**, R2 **-58.5478** (clearly not a unit-scale issue)
- Ours (affine calibrated on eval): MAE **0.0741**, RMSE **0.1171**, R2 **0.1914**
- RF (raw): MAE **0.0547**, RMSE **0.0855**, R2 **0.5692**

## Interpretation

1. There is a clear **distribution mismatch** between OPC and polyone/subset_5M for density (large positive mean shift).
2. Ours predictions on OPC eval are centered much closer to polyone than to OPC targets, indicating a strong **upward bias** on OPC.
3. Dividing by 1000 severely degrades performance, so this is **not** a simple global scaling/unit mistake.
4. A fitted affine correction substantially improves Ours, which suggests the error is dominated by a **systematic calibration bias** (offset/slope) rather than pure random noise.

Overall, the poor forward density performance appears to come from a combination of:

- domain shift between polyone-like data and OPC labels, and
- model calibration bias in the Ours density head on OPC.

## Caveats

- The affine correction is fitted on OPC eval itself, so it is diagnostic only (not a fair deployment setting).
- OPC eval sample size is small (`n=48`) relative to polyone (`n=5,000,000`), so uncertainty remains.
