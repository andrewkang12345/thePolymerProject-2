#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


WORK_ROOT = Path("/ocean/projects/cis260099p/smin1")
RELEASE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = RELEASE_ROOT / "forward_eval_comparison"


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def summarize_dist(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce")
    x = x[np.isfinite(x)]
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
        "q05": float(x.quantile(0.05)) if len(x) else float("nan"),
        "q50": float(x.quantile(0.50)) if len(x) else float("nan"),
        "q95": float(x.quantile(0.95)) if len(x) else float("nan"),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    opc_eval = pd.read_csv(WORK_ROOT / "opc_leakage_outputs_5m" / "opc_eval.csv")
    ours = pd.read_csv(WORK_ROOT / "ours" / "opc_eval_latest5m_struct_to_prop_predictions.csv")
    rf = pd.read_csv(WORK_ROOT / "RF" / "rf_oracle" / "preds_opc_eval.csv")

    eval_density = pd.to_numeric(opc_eval["Density"], errors="coerce")
    polyone_rho_chunks = []
    for parquet_path in sorted((WORK_ROOT / "polyone" / "subset_5M").glob("*.parquet")):
        tbl = pq.read_table(parquet_path, columns=["rho"])
        s = pd.to_numeric(tbl.column("rho").to_pandas(), errors="coerce")
        polyone_rho_chunks.append(s[np.isfinite(s)])
    polyone_density = pd.concat(polyone_rho_chunks, ignore_index=True)

    m = (
        opc_eval[["id", "Density"]]
        .merge(ours[["id", "pred_Density"]], on="id", how="inner")
        .merge(rf[["id", "pred_Density"]], on="id", how="inner", suffixes=("_ours", "_rf"))
    )
    m["Density"] = pd.to_numeric(m["Density"], errors="coerce")
    m["pred_Density_ours"] = pd.to_numeric(m["pred_Density_ours"], errors="coerce")
    m["pred_Density_rf"] = pd.to_numeric(m["pred_Density_rf"], errors="coerce")
    m = m.dropna(subset=["Density", "pred_Density_ours", "pred_Density_rf"]).copy()

    y = m["Density"].to_numpy(dtype=float)
    p_ours = m["pred_Density_ours"].to_numpy(dtype=float)
    p_rf = m["pred_Density_rf"].to_numpy(dtype=float)

    # scaling diagnostics: raw vs /1000 vs affine fit
    from numpy.linalg import lstsq

    A = np.vstack([p_ours, np.ones_like(p_ours)]).T
    a, b = lstsq(A, y, rcond=None)[0]  # y ~ a*p + b
    p_affine = a * p_ours + b

    diagnostics = {
        "n_eval_labeled_density": int(len(y)),
        "distribution": {
            "opc_eval_density": summarize_dist(eval_density),
            "polyone_subset5m_rho": summarize_dist(polyone_density),
            "ours_pred_density_on_eval": summarize_dist(pd.Series(p_ours)),
            "rf_pred_density_on_eval": summarize_dist(pd.Series(p_rf)),
        },
        "metrics_ours_density": {
            "raw": {"mae": mae(y, p_ours), "rmse": rmse(y, p_ours), "r2": r2(y, p_ours)},
            "divide_1000": {"mae": mae(y, p_ours / 1000.0), "rmse": rmse(y, p_ours / 1000.0), "r2": r2(y, p_ours / 1000.0)},
            "affine_fit_on_eval": {
                "transform": {"a": float(a), "b": float(b)},
                "mae": mae(y, p_affine),
                "rmse": rmse(y, p_affine),
                "r2": r2(y, p_affine),
            },
        },
        "metrics_rf_density_raw": {"mae": mae(y, p_rf), "rmse": rmse(y, p_rf), "r2": r2(y, p_rf)},
        "mean_shift_abs_polyone_minus_opc": float(abs(np.nanmean(polyone_density) - np.nanmean(eval_density))),
        "std_ratio_polyone_over_opc": float(np.nanstd(polyone_density) / max(np.nanstd(eval_density), 1e-12)),
    }

    (OUT_DIR / "density_diagnosis.json").write_text(json.dumps(diagnostics, indent=2))

    # quick visual
    plt.figure(figsize=(7, 5))
    plt.scatter(y, p_ours, s=14, alpha=0.7, label="Ours")
    plt.scatter(y, p_rf, s=14, alpha=0.7, label="RF")
    mn = float(min(np.min(y), np.min(p_ours), np.min(p_rf)))
    mx = float(max(np.max(y), np.max(p_ours), np.max(p_rf)))
    plt.plot([mn, mx], [mn, mx], "k--", linewidth=1)
    plt.xlabel("True Density (g/cm3)")
    plt.ylabel("Predicted Density")
    plt.title("Forward Density: Ours vs RF on OPC eval")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "density_pred_scatter_ours_vs_rf.png", dpi=180)
    plt.close()

    print("[done] wrote forward density diagnosis")


if __name__ == "__main__":
    main()
