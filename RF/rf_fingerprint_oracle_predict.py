#!/usr/bin/env python3
"""
Fingerprint + RF oracle/baseline predictor.

Loads trained RF models (one per property) and produces property predictions
for an input CSV containing polymer SMILES strings.

If ground-truth target columns exist, this script also computes metrics
(MAE/RMSE/R2 per property) over rows where that label is present.

Examples:

# Predict on opc_eval.csv (forward baseline numbers)
python rf_fingerprint_oracle_predict.py \
  --model_dir rf_oracle/models \
  --in_csv opc_eval.csv \
  --out_csv rf_oracle/preds_opc_eval.csv \
  --metrics_json rf_oracle/metrics_opc_eval.json

# Score generated candidates for inverse design (no labels required)
python rf_fingerprint_oracle_predict.py \
  --model_dir rf_oracle/models \
  --in_csv generated_candidates.csv \
  --out_csv oracle_scored_candidates.csv \
  --smiles_col SMILES
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from rdkit import Chem, DataStructs
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from rdkit.Chem import AllChem

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _try_mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(smiles.replace("*", "[H]"))
    return mol


def morgan_fp_bitvect(smiles: str, radius: int, n_bits: int) -> Optional[np.ndarray]:
    mol = _try_mol_from_smiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def featurize_smiles(
    smiles_list: List[str],
    radius: int,
    n_bits: int,
) -> Tuple[np.ndarray, np.ndarray]:
    valid_mask = np.zeros((len(smiles_list),), dtype=bool)
    feats: List[np.ndarray] = []
    idx_valid: List[int] = []

    for i, smi in tqdm(list(enumerate(smiles_list)), desc="Featurizing SMILES", total=len(smiles_list)):
        fp = morgan_fp_bitvect(smi, radius=radius, n_bits=n_bits)
        if fp is None:
            valid_mask[i] = False
            continue
        valid_mask[i] = True
        idx_valid.append(i)
        feats.append(fp)

    if len(feats) == 0:
        X = np.zeros((0, n_bits), dtype=np.uint8)
    else:
        X = np.vstack(feats).astype(np.uint8, copy=False)

    return X, valid_mask


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y_true))}


def weighted_property_mae(per_property_mae: Dict[str, float], weights: Dict[str, float]) -> float:
    num = 0.0
    den = 0.0
    for k, v in per_property_mae.items():
        w = float(weights.get(k, 1.0))
        if np.isnan(v):
            continue
        num += w * v
        den += w
    return float(num / den) if den > 0 else float("nan")


def parse_weights(weights_str: Optional[str], targets: List[str]) -> Dict[str, float]:
    weights = {t: 1.0 for t in targets}
    if not weights_str:
        return weights
    for chunk in weights_str.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"Invalid weights chunk: '{chunk}'. Expected key=value.")
        k, v = chunk.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k not in weights:
            raise ValueError(f"Unknown weight key '{k}'. Expected one of {targets}.")
        weights[k] = float(v)
    return weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="Directory containing rf_{prop}.joblib files.")
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--metrics_json", default=None, help="Optional: write metrics JSON if labels are present.")
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--smiles_col", default="SMILES")
    ap.add_argument("--targets", nargs="+", default=["Tg", "FFV", "Tc", "Density", "Rg"])
    ap.add_argument("--weights", default=None, help="Optional weights string, e.g. 'Tg=1,FFV=1,Tc=1,Density=1,Rg=1'.")

    # Must match training FP params:
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n_bits", type=int, default=2048)

    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    targets = list(args.targets)
    weights = parse_weights(args.weights, targets)

    df = pd.read_csv(args.in_csv)

    if args.smiles_col not in df.columns:
        raise ValueError(f"Missing smiles_col='{args.smiles_col}' in {args.in_csv}. Columns: {list(df.columns)}")

    X, valid_mask = featurize_smiles(df[args.smiles_col].tolist(), radius=args.radius, n_bits=args.n_bits)

    df_out = df.copy()
    for prop in targets:
        df_out[f"pred_{prop}"] = np.nan

    idx_valid = np.where(valid_mask)[0]
    Xv = X  # only valid rows, aligned with idx_valid order

    for prop in targets:
        path = model_dir / f"rf_{prop}.joblib"
        if not path.exists():
            print(f"[WARN] Missing model for {prop}: {path} (skipping)")
            continue
        model = joblib.load(path)
        preds = model.predict(Xv)
        df_out.loc[df_out.index[idx_valid], f"pred_{prop}"] = preds

    df_out.to_csv(args.out_csv, index=False)
    print(f"Wrote predictions to: {args.out_csv}")

    # Metrics if labels exist
    if args.metrics_json:
        metrics = {}
        per_prop_mae = {}
        for prop in targets:
            if prop not in df_out.columns:
                continue
            # Only rows with label and valid featurization
            mask = df_out[prop].notna() & df_out[f"pred_{prop}"].notna()
            if mask.sum() == 0:
                continue
            y_true = df_out.loc[mask, prop].to_numpy(dtype=float)
            y_pred = df_out.loc[mask, f"pred_{prop}"].to_numpy(dtype=float)
            m = regression_metrics(y_true, y_pred)
            metrics[prop] = m
            per_prop_mae[prop] = m["mae"]

        agg = {
            "per_property": metrics,
            "weighted_property_mae": weighted_property_mae(per_prop_mae, weights),
            "per_property_mae_used_for_weighted": per_prop_mae,
            "weights": weights,
            "valid_smiles": int(valid_mask.sum()),
            "total_rows": int(len(df_out)),
        }
        Path(args.metrics_json).write_text(json.dumps(agg, indent=2))
        print(f"Wrote metrics to: {args.metrics_json}")


if __name__ == "__main__":
    main()
