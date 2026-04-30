#!/usr/bin/env python3
"""
Validation/diagnostic pack for PolyNC vs Fingerprint+RF on Tg (same-sample comparison).

What it produces
----------------
Given a CSV like tg_eval_compare_polync_vs_rf.csv containing:
  - ground-truth Tg
  - PolyNC Tg predictions
  - RF Tg predictions
(and optionally id/SMILES columns),

this script computes:
  1) MAE/RMSE/R2 for PolyNC, RF, and dummy baselines (mean/median).
  2) Bootstrap 95% CI for delta metrics: (RF - PolyNC) in MAE/RMSE/R2.
  3) Correlations.
  4) Scatter plots (y_true vs y_pred) and residual plots.
  5) Top-|error| examples saved as CSV for quick inspection.

Usage
-----
python validate_tg_polync_vs_rf.py \
  --csv tg_eval_compare_polync_vs_rf.csv \
  --out_dir tg_diag_out \
  --y_col Tg --polync_col pred_polync --rf_col pred_rf \
  --smiles_col SMILES --id_col id \
  --n_boot 5000 --seed 42 --topk 20

If you don't provide column names, the script will try to infer them,
but explicit is safer.

Outputs
-------
- metrics.json
- metrics_table.csv
- bootstrap_ci.json
- scatter_polync.png / scatter_rf.png
- residual_polync.png / residual_rf.png
- top_errors.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _infer_col(df: pd.DataFrame, kind: str) -> Optional[str]:
    cols = list(df.columns)

    def first_match(pred):
        for c in cols:
            if pred(c):
                return c
        return None

    if kind == "y":
        # Prefer exact Tg, else any column that looks like true Tg
        if "Tg" in cols:
            return "Tg"
        return first_match(lambda c: ("tg" in c.lower()) and ("true" in c.lower() or "label" in c.lower() or c.lower().endswith("y")))
    if kind == "polync":
        # Prefer numeric parse column over raw decode strings (e.g. "<pad> 123").
        for c in cols:
            cl = c.lower()
            if "polync" in cl and ("_num" in cl or cl.endswith("num")):
                return c
        return first_match(lambda c: "polync" in c.lower())
    if kind == "rf":
        for c in cols:
            cl = c.lower()
            if ("rf" in cl or cl.startswith("pred_")) and ("_num" in cl or "pred_tg" in cl):
                if "polync" in cl:
                    continue
                return c
        return first_match(
            lambda c: ("rf" in c.lower())
            and ("pred" in c.lower() or "yhat" in c.lower() or "predict" in c.lower() or c.lower().startswith("rf"))
        )
    if kind == "smiles":
        return first_match(lambda c: c.lower() in ["smiles", "psmiles", "p_smiles"])
    if kind == "id":
        return first_match(lambda c: c.lower() in ["id", "idx", "index"])
    return None


def mae(y, p) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p) -> float:
    if len(y) < 2:
        return float("nan")
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def corr(y, p) -> float:
    if len(y) < 2:
        return float("nan")
    if np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def metrics_for(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    return {
        "mae": mae(y, p),
        "rmse": rmse(y, p),
        "r2": r2(y, p),
        "corr": corr(y, p),
        "n": int(len(y)),
    }


def bootstrap_delta(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    """
    Bootstrap 95% CI for delta metrics (B - A).
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = {"mae": [], "rmse": [], "r2": []}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        a = p_a[idx]
        b = p_b[idx]
        deltas["mae"].append(mae(yb, b) - mae(yb, a))
        deltas["rmse"].append(rmse(yb, b) - rmse(yb, a))
        deltas["r2"].append(r2(yb, b) - r2(yb, a))

    out = {}
    for k, arr in deltas.items():
        arr = np.array(arr, dtype=float)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[k] = {
            "delta_mean": float(np.mean(arr)),
            "delta_median": float(np.median(arr)),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
        }
    return out


def save_scatter(y: np.ndarray, p: np.ndarray, title: str, out_path: Path) -> None:
    plt.figure()
    plt.scatter(y, p, s=18)
    # identity line
    mn = float(min(np.min(y), np.min(p)))
    mx = float(max(np.max(y), np.max(p)))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("True Tg")
    plt.ylabel("Pred Tg")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_residual(y: np.ndarray, p: np.ndarray, title: str, out_path: Path) -> None:
    res = y - p
    plt.figure()
    plt.scatter(y, res, s=18)
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("True Tg")
    plt.ylabel("Residual (true - pred)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--y_col", default=None)
    ap.add_argument("--polync_col", default=None)
    ap.add_argument("--rf_col", default=None)
    ap.add_argument("--smiles_col", default=None)
    ap.add_argument("--id_col", default=None)

    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topk", type=int, default=20)

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    y_col = args.y_col or _infer_col(df, "y")
    polync_col = args.polync_col or _infer_col(df, "polync")
    rf_col = args.rf_col or _infer_col(df, "rf")
    smiles_col = args.smiles_col or _infer_col(df, "smiles")
    id_col = args.id_col or _infer_col(df, "id")

    missing = [("y_col", y_col), ("polync_col", polync_col), ("rf_col", rf_col)]
    missing = [k for k, v in missing if v is None]
    if missing:
        raise ValueError(
            f"Could not infer required columns: {missing}. "
            f"Provide them explicitly. Available columns: {list(df.columns)}"
        )

    # Coerce numeric
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df[polync_col] = pd.to_numeric(df[polync_col], errors="coerce")
    df[rf_col] = pd.to_numeric(df[rf_col], errors="coerce")

    # Keep rows with all three present
    mask = df[y_col].notna() & df[polync_col].notna() & df[rf_col].notna()
    d = df.loc[mask].copy()
    if len(d) == 0:
        raise RuntimeError("No rows with non-null y/polync/rf. Check column names or input CSV.")

    y = d[y_col].to_numpy(dtype=float)
    p_polync = d[polync_col].to_numpy(dtype=float)
    p_rf = d[rf_col].to_numpy(dtype=float)

    # Dummy baselines
    mean_pred = np.full_like(y, fill_value=float(np.mean(y)))
    median_pred = np.full_like(y, fill_value=float(np.median(y)))

    m_polync = metrics_for(y, p_polync)
    m_rf = metrics_for(y, p_rf)
    m_mean = metrics_for(y, mean_pred)
    m_median = metrics_for(y, median_pred)

    metrics = {
        "columns_used": {
            "y_col": y_col,
            "polync_col": polync_col,
            "rf_col": rf_col,
            "smiles_col": smiles_col,
            "id_col": id_col,
        },
        "polyNC": m_polync,
        "RF": m_rf,
        "DummyMean": m_mean,
        "DummyMedian": m_median,
        "n_rows_used": int(len(d)),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Table CSV
    table = pd.DataFrame([
        {"method": "PolyNC", **m_polync},
        {"method": "RF", **m_rf},
        {"method": "DummyMean", **m_mean},
        {"method": "DummyMedian", **m_median},
    ])
    table.to_csv(out_dir / "metrics_table.csv", index=False)

    # Bootstrap delta RF - PolyNC
    ci = bootstrap_delta(y=y, p_a=p_polync, p_b=p_rf, n_boot=args.n_boot, seed=args.seed)
    ci_out = {
        "delta_definition": "RF - PolyNC",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "ci95": ci,
    }
    (out_dir / "bootstrap_ci.json").write_text(json.dumps(ci_out, indent=2))

    # Plots
    save_scatter(y, p_polync, f"PolyNC scatter (n={len(y)})", out_dir / "scatter_polync.png")
    save_scatter(y, p_rf, f"RF scatter (n={len(y)})", out_dir / "scatter_rf.png")
    save_residual(y, p_polync, f"PolyNC residuals (n={len(y)})", out_dir / "residual_polync.png")
    save_residual(y, p_rf, f"RF residuals (n={len(y)})", out_dir / "residual_rf.png")

    # Top errors
    d["_abs_err_polync"] = np.abs(d[polync_col] - d[y_col])
    d["_abs_err_rf"] = np.abs(d[rf_col] - d[y_col])
    d["_err_gap_rf_minus_polync"] = d["_abs_err_rf"] - d["_abs_err_polync"]

    cols_to_keep = []
    if id_col and id_col in d.columns:
        cols_to_keep.append(id_col)
    if smiles_col and smiles_col in d.columns:
        cols_to_keep.append(smiles_col)
    cols_to_keep += [y_col, polync_col, rf_col, "_abs_err_polync", "_abs_err_rf", "_err_gap_rf_minus_polync"]

    top_err = d.sort_values("_abs_err_polync", ascending=False).head(args.topk)[cols_to_keep].copy()
    top_err["rank_by"] = "abs_err_polync"
    top_err2 = d.sort_values("_abs_err_rf", ascending=False).head(args.topk)[cols_to_keep].copy()
    top_err2["rank_by"] = "abs_err_rf"
    top_err3 = d.sort_values("_err_gap_rf_minus_polync", ascending=False).head(args.topk)[cols_to_keep].copy()
    top_err3["rank_by"] = "err_gap_rf_minus_polync (RF worse)"
    top_err4 = d.sort_values("_err_gap_rf_minus_polync", ascending=True).head(args.topk)[cols_to_keep].copy()
    top_err4["rank_by"] = "err_gap_rf_minus_polync (PolyNC worse)"

    top_all = pd.concat([top_err, top_err2, top_err3, top_err4], axis=0, ignore_index=True)
    top_all.to_csv(out_dir / "top_errors.csv", index=False)

    print(f"[OK] Wrote outputs under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
