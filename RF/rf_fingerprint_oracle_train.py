#!/usr/bin/env python3
"""
Fingerprint + RandomForest (RF) baseline / oracle trainer.

This script trains a separate RandomForestRegressor per target property using
RDKit Morgan fingerprints (ECFP-style) computed from polymer SMILES strings.

Intended uses:
  (i) Forward prediction baseline: structure -> property
  (ii) Oracle predictor for inverse design: score generated structures for property consistency

Typical workflow:
  1) Train on oracle_train split
  2) Evaluate oracle error on oracle_val split (report MAE/RMSE/R2 per property)
  3) Reuse the saved models to predict on opc_eval / MD sets / generated candidates

Example:
  python rf_fingerprint_oracle_train.py \
    --train_csv opc_oracle_train.csv \
    --val_csv opc_oracle_val.csv \
    --out_dir rf_oracle \
    --targets Tg FFV Tc Density Rg \
    --n_estimators 500 --n_jobs -1

Dependencies:
  - pandas, numpy, scikit-learn, joblib, tqdm
  - RDKit (rdkit)
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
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

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# Fingerprint utilities
# -----------------------------

def _try_mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    """
    Robust-ish SMILES parsing.
    We keep polymer connection points '*' as-is because RDKit can parse wildcard atoms.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol

    # Fallback: try replacing '*' with '[H]' (rarely helps; optional)
    mol = Chem.MolFromSmiles(smiles.replace("*", "[H]"))
    if mol is not None:
        return mol

    return None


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
    show_progress: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      X: (N_valid, n_bits) uint8 array
      valid_mask: (N,) bool array (True if parsed/featurized)
    """
    valid_mask = np.zeros((len(smiles_list),), dtype=bool)
    feats: List[np.ndarray] = []

    iterator = enumerate(smiles_list)
    if show_progress:
        iterator = tqdm(list(iterator), desc="Featurizing SMILES", total=len(smiles_list))

    for i, smi in iterator:
        fp = morgan_fp_bitvect(smi, radius=radius, n_bits=n_bits)
        if fp is None:
            valid_mask[i] = False
            continue
        valid_mask[i] = True
        feats.append(fp)

    if len(feats) == 0:
        X = np.zeros((0, n_bits), dtype=np.uint8)
    else:
        X = np.vstack(feats).astype(np.uint8, copy=False)
    return X, valid_mask


# -----------------------------
# Metrics
# -----------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(len(y_true))}


def weighted_property_mae(per_property_mae: Dict[str, float], weights: Dict[str, float]) -> float:
    """
    Weighted mean of per-property MAE values.
    Only properties present in per_property_mae are used.
    """
    num = 0.0
    den = 0.0
    for k, v in per_property_mae.items():
        w = float(weights.get(k, 1.0))
        if np.isnan(v):
            continue
        num += w * v
        den += w
    return float(num / den) if den > 0 else float("nan")


# -----------------------------
# I/O helpers
# -----------------------------

def load_csv(path: str, id_col: str, smiles_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise ValueError(f"Missing id_col='{id_col}' in {path}. Columns: {list(df.columns)}")
    if smiles_col not in df.columns:
        raise ValueError(f"Missing smiles_col='{smiles_col}' in {path}. Columns: {list(df.columns)}")
    return df


def ensure_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# -----------------------------
# Main training logic
# -----------------------------

@dataclass
class RFConfig:
    radius: int = 2
    n_bits: int = 2048
    n_estimators: int = 500
    max_depth: Optional[int] = None
    min_samples_leaf: int = 1
    max_features: str = "sqrt"
    n_jobs: int = -1
    random_state: int = 42


def train_one_property(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    prop: str,
    smiles_col: str,
    cfg: RFConfig,
) -> Tuple[RandomForestRegressor, Dict[str, float], pd.DataFrame]:
    """
    Train RF for one property and evaluate on val.
    Returns:
      model, metrics dict, val_pred_df (id/smiles/true/pred for rows with labels & valid featurization)
    """
    # Select labeled rows for this property
    tr = df_train[df_train[prop].notna()].copy()
    va = df_val[df_val[prop].notna()].copy()

    # Featurize
    X_tr, m_tr = featurize_smiles(tr[smiles_col].tolist(), cfg.radius, cfg.n_bits, show_progress=False)
    X_va, m_va = featurize_smiles(va[smiles_col].tolist(), cfg.radius, cfg.n_bits, show_progress=False)

    tr_valid = tr.iloc[np.where(m_tr)[0]].copy()
    va_valid = va.iloc[np.where(m_va)[0]].copy()

    if len(tr_valid) == 0:
        raise RuntimeError(f"No valid training molecules for property '{prop}'.")
    if len(va_valid) == 0:
        # Still train, but metrics will be NaN
        y_tr = tr_valid[prop].to_numpy(dtype=float)
        model = RandomForestRegressor(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            min_samples_leaf=cfg.min_samples_leaf,
            max_features=cfg.max_features,
            n_jobs=cfg.n_jobs,
            random_state=cfg.random_state,
        )
        model.fit(X_tr, y_tr)
        metrics = {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "n": 0}
        pred_df = va_valid[[smiles_col]].copy()
        pred_df[f"true_{prop}"] = np.nan
        pred_df[f"pred_{prop}"] = np.nan
        return model, metrics, pred_df

    y_tr = tr_valid[prop].to_numpy(dtype=float)
    y_va = va_valid[prop].to_numpy(dtype=float)

    model = RandomForestRegressor(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        max_features=cfg.max_features,
        n_jobs=cfg.n_jobs,
        random_state=cfg.random_state,
    )
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_va)
    metrics = regression_metrics(y_va, y_pred)

    pred_df = va_valid[[smiles_col]].copy()
    pred_df[f"true_{prop}"] = y_va
    pred_df[f"pred_{prop}"] = y_pred
    return model, metrics, pred_df


def parse_weights(weights_str: Optional[str], targets: List[str]) -> Dict[str, float]:
    """
    Parse weights from "Tg=1,FFV=1,Tc=1,Density=1,Rg=1" style.
    Missing keys default to 1.0.
    """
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
    ap.add_argument("--train_csv", required=True, help="CSV with oracle_train split (must include SMILES + target columns).")
    ap.add_argument("--val_csv", required=True, help="CSV with oracle_val split (held-out for oracle error reporting).")
    ap.add_argument("--out_dir", required=True, help="Output directory to write models + metrics.")
    ap.add_argument("--id_col", default="id")
    ap.add_argument("--smiles_col", default="SMILES")
    ap.add_argument("--targets", nargs="+", default=["Tg", "FFV", "Tc", "Density", "Rg"])
    ap.add_argument("--weights", default=None, help="Optional: weights for weighted property MAE, e.g. 'Tg=1,FFV=1,Tc=1,Density=1,Rg=1'.")

    # Fingerprint params
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n_bits", type=int, default=2048)

    # RF params
    ap.add_argument("--n_estimators", type=int, default=500)
    ap.add_argument("--max_depth", type=int, default=None)
    ap.add_argument("--min_samples_leaf", type=int, default=1)
    ap.add_argument("--max_features", default="sqrt")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--random_state", type=int, default=42)

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    models_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    targets = list(args.targets)
    weights = parse_weights(args.weights, targets)

    cfg = RFConfig(
        radius=args.radius,
        n_bits=args.n_bits,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features=args.max_features,
        n_jobs=args.n_jobs,
        random_state=args.random_state,
    )

    df_train = ensure_numeric(load_csv(args.train_csv, args.id_col, args.smiles_col), targets)
    df_val = ensure_numeric(load_csv(args.val_csv, args.id_col, args.smiles_col), targets)

    # Save manifest
    manifest = {
        "train_csv": os.path.abspath(args.train_csv),
        "val_csv": os.path.abspath(args.val_csv),
        "id_col": args.id_col,
        "smiles_col": args.smiles_col,
        "targets": targets,
        "weights": weights,
        "rf_config": asdict(cfg),
        "label_counts": {
            "train": {t: int(df_train[t].notna().sum()) if t in df_train.columns else 0 for t in targets},
            "val": {t: int(df_val[t].notna().sum()) if t in df_val.columns else 0 for t in targets},
        },
    }
    (out_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2))

    all_metrics: Dict[str, Dict[str, float]] = {}
    per_prop_mae: Dict[str, float] = {}

    # Train per property
    val_pred_frames = []
    for prop in targets:
        if prop not in df_train.columns:
            print(f"[WARN] target '{prop}' not found in train CSV; skipping.")
            continue
        if prop not in df_val.columns:
            print(f"[WARN] target '{prop}' not found in val CSV; skipping.")
            continue

        if int(df_train[prop].notna().sum()) == 0:
            print(f"[WARN] target '{prop}' has 0 labeled rows in train; skipping.")
            continue

        print(f"\n=== Training RF for property: {prop} ===")
        model, metrics, pred_df = train_one_property(df_train, df_val, prop, args.smiles_col, cfg)
        joblib.dump(model, models_dir / f"rf_{prop}.joblib")
        all_metrics[prop] = metrics
        per_prop_mae[prop] = metrics.get("mae", float("nan"))
        val_pred_frames.append(pred_df)

        print(f"[VAL] {prop}: MAE={metrics['mae']:.6g} RMSE={metrics['rmse']:.6g} R2={metrics['r2']:.6g} (n={metrics['n']})")

    # Aggregate
    agg = {
        "weighted_property_mae": weighted_property_mae(per_prop_mae, weights),
        "per_property": all_metrics,
        "per_property_mae_used_for_weighted": per_prop_mae,
        "weights": weights,
    }
    (out_dir / "metrics_oracle_val.json").write_text(json.dumps(agg, indent=2))

    # Save a joined validation predictions table (outer-join on SMILES order is messy; we just concatenate columns by index per prop)
    # For interpretability, we also dump per-property prediction tables individually.
    for prop, metrics in all_metrics.items():
        # Re-run quickly to dump a per-property val preds table with id/smiles if desired.
        pass

    # For convenience, create a wide val preds CSV aligned to df_val rows:
    # We'll compute fingerprints once per df_val row and run all models on the same X.
    print("\n=== Writing wide oracle_val predictions CSV ===")
    X_val, mask_val = featurize_smiles(df_val[args.smiles_col].tolist(), cfg.radius, cfg.n_bits, show_progress=True)
    df_out = df_val.copy()
    # Initialize preds with NaN
    for prop in targets:
        df_out[f"pred_{prop}"] = np.nan

    if mask_val.sum() > 0:
        idx_valid = np.where(mask_val)[0]
        Xv = X_val  # already only valid rows due to featurize_smiles design
        # Important: X_val corresponds only to valid rows; mapping is idx_valid order
        for prop in targets:
            model_path = models_dir / f"rf_{prop}.joblib"
            if not model_path.exists():
                continue
            model = joblib.load(model_path)
            preds = model.predict(Xv)
            df_out.loc[df_out.index[idx_valid], f"pred_{prop}"] = preds

    df_out.to_csv(out_dir / "preds_oracle_val.csv", index=False)

    print(f"\nDone. Models saved to: {models_dir}")
    print(f"Val metrics saved to: {out_dir / 'metrics_oracle_val.json'}")
    print(f"Val preds saved to: {out_dir / 'preds_oracle_val.csv'}")


if __name__ == "__main__":
    main()
