#!/usr/bin/env python3
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/ocean/projects/cis260099p/smin1")
OUT_DIR = ROOT / "forward_eval_comparison"


def first_float(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip()
    if not s:
        return np.nan
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if not m:
        return np.nan
    try:
        return float(m.group(0))
    except Exception:
        return np.nan


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0:
        return np.nan
    return 1.0 - ss_res / ss_tot


def corr(y, p):
    if len(y) < 2:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def evaluate_with_transform(y_true, y_pred_raw, transform):
    p = transform(y_pred_raw)
    mask = np.isfinite(y_true) & np.isfinite(p)
    y = y_true[mask]
    pred = p[mask]
    if len(y) == 0:
        return None
    return {
        "n": int(len(y)),
        "mae": mae(y, pred),
        "rmse": rmse(y, pred),
        "r2": r2(y, pred),
        "corr": corr(y, pred),
    }


def best_unit_transform(y_true, y_pred_raw, transforms):
    best_name = None
    best_metrics = None
    for name, tf in transforms.items():
        m = evaluate_with_transform(y_true, y_pred_raw, tf)
        if m is None:
            continue
        if best_metrics is None or m["mae"] < best_metrics["mae"]:
            best_name = name
            best_metrics = m
    return best_name, best_metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    opc_eval_path = ROOT / "opc_leakage_outputs_5m" / "opc_eval.csv"
    rf_path = ROOT / "RF" / "rf_oracle" / "preds_opc_eval.csv"
    polync_path = ROOT / "opc_leakage_outputs_5m" / "opc_eval_tgnonnull_polync_tg_pred.csv"
    ours_path = ROOT / "ours" / "opc_eval_latest5m_struct_to_prop_predictions.csv"
    gem_tg_path = ROOT / "gemini" / "gemini_opc_forward_tg46" / "results.csv"
    gem_den_path = ROOT / "gemini" / "gemini_opc_forward_density48" / "results.csv"

    opc = pd.read_csv(opc_eval_path)[["id", "Tg", "Density"]].copy()
    opc["id"] = pd.to_numeric(opc["id"], errors="coerce")
    opc = opc.dropna(subset=["id"]).copy()
    opc["id"] = opc["id"].astype(np.int64)

    rf = pd.read_csv(rf_path)[["id", "pred_Tg", "pred_Density"]].copy()
    rf["id"] = pd.to_numeric(rf["id"], errors="coerce").astype("Int64")
    rf = rf.dropna(subset=["id"]).copy()
    rf["id"] = rf["id"].astype(np.int64)

    polync = pd.read_csv(polync_path)[["id", "polync_pred_Tg"]].copy()
    polync["id"] = pd.to_numeric(polync["id"], errors="coerce").astype("Int64")
    polync = polync.dropna(subset=["id"]).copy()
    polync["id"] = polync["id"].astype(np.int64)
    polync["polync_pred_Tg_num"] = polync["polync_pred_Tg"].map(first_float)

    ours = pd.read_csv(ours_path)[["id", "pred_Tg", "pred_Density"]].copy()
    ours["id"] = pd.to_numeric(ours["id"], errors="coerce").astype("Int64")
    ours = ours.dropna(subset=["id"]).copy()
    ours["id"] = ours["id"].astype(np.int64)

    gem_tg = pd.read_csv(gem_tg_path)[["id", "pred_Tg"]].copy()
    gem_tg["id"] = pd.to_numeric(gem_tg["id"], errors="coerce").astype("Int64")
    gem_tg = gem_tg.dropna(subset=["id"]).copy()
    gem_tg["id"] = gem_tg["id"].astype(np.int64)

    gem_den = pd.read_csv(gem_den_path)[["id", "pred_Density"]].copy()
    gem_den["id"] = pd.to_numeric(gem_den["id"], errors="coerce").astype("Int64")
    gem_den = gem_den.dropna(subset=["id"]).copy()
    gem_den["id"] = gem_den["id"].astype(np.int64)

    methods = {
        "RF": {
            "path": str(rf_path),
            "props": {"Tg": "pred_Tg", "Density": "pred_Density"},
            "df": rf,
            "stated_units": {"Tg": "C", "Density": "g_cm3"},
        },
        "polyNC": {
            "path": str(polync_path),
            "props": {"Tg": "polync_pred_Tg_num"},
            "df": polync,
            "stated_units": {"Tg": "C"},
        },
        "Ours": {
            "path": str(ours_path),
            "props": {"Tg": "pred_Tg", "Density": "pred_Density"},
            "df": ours,
            "stated_units": {"Tg": "K", "Density": "g_cm3"},
        },
        "Gemini": {
            "path": {"Tg": str(gem_tg_path), "Density": str(gem_den_path)},
            "props": {"Tg": "pred_Tg", "Density": "pred_Density"},
            "df": {"Tg": gem_tg, "Density": gem_den},
            "stated_units": {"Tg": "unknown", "Density": "unknown"},
        },
    }

    tg_transforms = {
        "C": lambda x: x,
        "K": lambda x: x - 273.15,
        "F": lambda x: (x - 32.0) * (5.0 / 9.0),
    }
    den_transforms = {
        "g_cm3": lambda x: x,
        "kg_m3": lambda x: x / 1000.0,
    }

    rows = []
    unit_rows = []

    for method_name, meta in methods.items():
        for prop in ["Tg", "Density"]:
            if prop not in meta["props"]:
                continue

            if method_name == "Gemini":
                pred_df = meta["df"][prop]
                src_path = meta["path"][prop]
            else:
                pred_df = meta["df"]
                src_path = meta["path"]

            pred_col = meta["props"][prop]
            merged = opc[["id", prop]].merge(pred_df[["id", pred_col]], on="id", how="inner")
            y_true = pd.to_numeric(merged[prop], errors="coerce").to_numpy(dtype=float)
            y_pred_raw = pd.to_numeric(merged[pred_col], errors="coerce").to_numpy(dtype=float)

            if prop == "Tg":
                best_unit, best_metrics = best_unit_transform(y_true, y_pred_raw, tg_transforms)
            else:
                best_unit, best_metrics = best_unit_transform(y_true, y_pred_raw, den_transforms)

            if best_metrics is None:
                continue

            rows.append(
                {
                    "method": method_name,
                    "property": prop,
                    "mae": best_metrics["mae"],
                    "rmse": best_metrics["rmse"],
                    "r2": best_metrics["r2"],
                    "corr": best_metrics["corr"],
                    "n": best_metrics["n"],
                }
            )
            unit_rows.append(
                {
                    "method": method_name,
                    "property": prop,
                    "source_path": src_path,
                    "declared_or_expected_unit": meta["stated_units"].get(prop, "unknown"),
                    "inferred_best_unit": best_unit,
                }
            )

    metrics_df = pd.DataFrame(rows).sort_values(["property", "method"]).reset_index(drop=True)
    units_df = pd.DataFrame(unit_rows).sort_values(["property", "method"]).reset_index(drop=True)

    metrics_df.to_csv(OUT_DIR / "forward_metrics_by_method.csv", index=False)
    units_df.to_csv(OUT_DIR / "forward_sources_and_units.csv", index=False)

    combined = {
        "dataset": str(opc_eval_path),
        "target_units": {"Tg": "C", "Density": "g_cm3"},
        "methods": list(methods.keys()),
        "sources_and_units": units_df.to_dict(orient="records"),
        "metrics": metrics_df.to_dict(orient="records"),
    }
    with open(OUT_DIR / "forward_comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    # Plot
    props = [p for p in ["Tg", "Density"] if p in metrics_df["property"].unique().tolist()]
    fig, axes = plt.subplots(len(props), 4, figsize=(16, 4 * len(props)), squeeze=False)
    metric_names = ["mae", "rmse", "r2", "corr"]
    metric_labels = {
        "mae": "MAE ↓",
        "rmse": "RMSE ↓",
        "r2": "R² ↑",
        "corr": "Corr ↑",
    }

    for i, prop in enumerate(props):
        sub = metrics_df[metrics_df["property"] == prop].copy()
        sub = sub.sort_values("method")
        for j, m in enumerate(metric_names):
            ax = axes[i, j]
            ax.bar(sub["method"], sub[m], color=["#4c78a8", "#f58518", "#54a24b", "#b279a2"][: len(sub)])
            ax.set_title(f"{prop} - {metric_labels[m]}")
            ax.tick_params(axis="x", rotation=20)
            for k, v in enumerate(sub[m].tolist()):
                if isinstance(v, float) and math.isfinite(v):
                    ax.text(k, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Metric Direction: ↓ Lower is Better, ↑ Higher is Better", fontsize=12, y=1.02)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "forward_method_comparison.png", dpi=180)
    plt.close(fig)

    print(f"[done] {OUT_DIR}")
    print((OUT_DIR / "forward_sources_and_units.csv").as_posix())
    print((OUT_DIR / "forward_metrics_by_method.csv").as_posix())
    print((OUT_DIR / "forward_comparison_summary.json").as_posix())
    print((OUT_DIR / "forward_method_comparison.png").as_posix())


if __name__ == "__main__":
    main()
