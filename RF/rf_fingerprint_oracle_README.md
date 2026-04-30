# Fingerprint + RF baseline / oracle (OPC)

This pair of scripts implements the **Fingerprint + RandomForest** model described in the midway report as:
- a simple, transparent **forward prediction** baseline (structure -> properties), and
- an **oracle predictor** for inverse design evaluation (property consistency scoring).

Files:
- `rf_fingerprint_oracle_train.py`: train on `opc_oracle_train.csv`, evaluate oracle error on `opc_oracle_val.csv`, save models.
- `rf_fingerprint_oracle_predict.py`: load saved models and predict on any CSV with a `SMILES` column (e.g., `opc_eval.csv` or generated candidates).

## 1) Train RF models + report oracle validation error

```bash
python rf_fingerprint_oracle_train.py \
  --train_csv opc_oracle_train.csv \
  --val_csv opc_oracle_val.csv \
  --out_dir rf_oracle \
  --targets Tg FFV Tc Density Rg \
  --radius 2 --n_bits 2048 \
  --n_estimators 500 --n_jobs -1
```

Outputs:
- `rf_oracle/models/rf_<prop>.joblib` (one per property)
- `rf_oracle/metrics_oracle_val.json` (MAE/RMSE/R2 per property + weighted MAE)
- `rf_oracle/preds_oracle_val.csv` (wide preds table)

## 2) Predict on `opc_eval.csv` (forward baseline numbers)

```bash
python rf_fingerprint_oracle_predict.py \
  --model_dir rf_oracle/models \
  --in_csv opc_eval.csv \
  --out_csv rf_oracle/preds_opc_eval.csv \
  --metrics_json rf_oracle/metrics_opc_eval.json
```

## 3) Score generated candidates (oracle for inverse design)

If your generations are in a CSV with a `SMILES` column, you can do:

```bash
python rf_fingerprint_oracle_predict.py \
  --model_dir rf_oracle/models \
  --in_csv generations.csv \
  --out_csv generations_oracle_scored.csv
```

If there are no ground-truth labels in `generations.csv`, the script will still write predictions, and will skip metrics if you do not pass `--metrics_json`.

## Notes

- Missing labels are expected. Each property model is trained on rows where that property's label is present.
- RDKit parsing should accept polymer connection-point SMILES with `*`; a small fallback that replaces `*` with `[H]` is included.
