#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "backward_eval_comparison"


def load_oracle_sweep_status_rows() -> list[dict]:
    sweep_root = ROOT / "RF" / "oracle_guided_search_k_sweep" / "k_sweep_ours92_seed42_manual"
    rows: list[dict] = []
    for k_dir in sorted(sweep_root.glob("K*/")):
        if not k_dir.is_dir():
            continue
        k = int(k_dir.name[1:])
        summary_path = k_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        rows.append(
            {
                "method": "oracle_guided_search",
                "model": "RF_oracle_parquet",
                "status": "evaluated",
                "K": k,
                "source": str((k_dir / "results.csv").resolve()),
                "n_targets_scored": int(summary.get("n_targets_scored", 0)),
                "n_targets_skipped_no_valid": int(summary.get("n_targets_skipped_no_valid", 0)),
                "distance_mean": float(summary.get("distance_mean", np.nan)),
                "distance_median": float(summary.get("distance_median", np.nan)),
                "uniqueness": float(summary.get("uniqueness", np.nan)),
            }
        )
    return rows


def load_ours_status_rows() -> list[dict]:
    # Prefer local copy if present; fallback to original project path on this machine.
    ours_root = ROOT / "thePolymerProject-2" / "inference" / "prop_to_struct" / "oracle_best_of_k"
    if not ours_root.exists():
        ours_root = Path("/ocean/projects/cis260099p/smin1/thePolymerProject-2/inference/prop_to_struct/oracle_best_of_k")
    rows: list[dict] = []
    for k_dir in sorted(ours_root.glob("K*/")):
        if not k_dir.is_dir():
            continue
        k = int(k_dir.name[1:])
        summary_path = k_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        rows.append(
            {
                "method": "ours_prop_to_struct",
                "model": "poly_any2any_D_t5pretrain",
                "status": "evaluated",
                "K": k,
                "source": str((k_dir / "results.csv").resolve()),
                "n_targets_scored": int(summary.get("n_targets_scored", 0)),
                "n_targets_skipped_no_valid": int(summary.get("n_targets_skipped", 0)),
                "distance_mean": float(summary.get("distance_mean", np.nan)),
                "distance_median": float(summary.get("distance_median", np.nan)),
                "uniqueness": float(summary.get("uniqueness", np.nan)),
            }
        )
    return rows


def load_gemini_status_row() -> dict:
    gem_summary_path = ROOT / "gemini" / "gemini_inverse_ours92_nr4_m31flite" / "oracle_best_of_k" / "summary.json"
    summary = json.loads(gem_summary_path.read_text())
    return {
        "method": "gemini_inverse",
        "model": "gemini-3.1-flash-lite-preview",
        "status": "evaluated",
        "K": int(summary.get("K", 4)),
        # Keep summary source for status, but include results CSV for MAE extraction.
        "source": str(gem_summary_path.resolve()),
        "results_csv": str((gem_summary_path.parent / "results.csv").resolve()),
        "n_targets_scored": int(summary.get("n_targets_scored", 0)),
        "n_targets_skipped_no_valid": int(summary.get("n_targets_skipped", 0)),
        "distance_mean": float(summary.get("distance_mean", np.nan)),
        "distance_median": float(summary.get("distance_median", np.nan)),
        "uniqueness": float(summary.get("uniqueness", np.nan)),
    }


def property_rows_for_method(method: str, k: int, source_csv: str) -> list[dict]:
    df = pd.read_csv(source_csv)
    rows: list[dict] = []
    for prop in ["Tg", "FFV", "Tc", "Density", "Rg"]:
        col = f"abs_err_{prop}"
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        s = s[np.isfinite(s)]
        if len(s) == 0:
            continue
        rows.append(
            {
                "method": method,
                "K": int(k),
                "property": prop,
                "mae": float(s.mean()),
                "n": int(len(s)),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    status_rows = []
    status_rows.extend(load_oracle_sweep_status_rows())
    status_rows.extend(load_ours_status_rows())
    status_rows.append(load_gemini_status_row())

    status_df = pd.DataFrame(status_rows).sort_values(["method", "K"]).reset_index(drop=True)
    status_df.to_csv(OUT_DIR / "backward_eval_status_v3_with_gemini.csv", index=False)
    (OUT_DIR / "backward_eval_status_v3_with_gemini.json").write_text(
        json.dumps(
            {
                "dataset": str((OUT_DIR / "opc_eval_ours92.csv").resolve()),
                "rows": status_df.to_dict(orient="records"),
            },
            indent=2,
        )
    )

    mae_rows: list[dict] = []
    for _, row in status_df.iterrows():
        source_csv = None
        if "results_csv" in status_df.columns and isinstance(row.get("results_csv"), str):
            if row.get("results_csv", "").endswith(".csv"):
                source_csv = row["results_csv"]
        if source_csv is None and isinstance(row.get("source"), str) and row.get("source", "").endswith(".csv"):
            source_csv = row["source"]
        if source_csv is None:
            continue
        mae_rows.extend(property_rows_for_method(row["method"], int(row["K"]), source_csv))
    mae_df = pd.DataFrame(mae_rows).sort_values(["property", "method", "K"]).reset_index(drop=True)
    mae_df.to_csv(OUT_DIR / "backward_property_mae_by_k_v3_with_gemini.csv", index=False)

    # Plot 1: split into 3 panels like v2 style
    fig_m, axes_m = plt.subplots(1, 3, figsize=(15, 3.8))
    panels = [
        ("distance_mean", "Distance (mean) ↓"),
        ("distance_median", "Distance (median) ↓"),
        ("uniqueness", "Uniqueness ↑"),
    ]
    method_styles = [
        ("oracle_guided_search", "Oracle-guided", "o"),
        ("ours_prop_to_struct", "Ours", "s"),
        ("gemini_inverse", "Gemini", "^"),
    ]
    for ax, (metric_col, ylab) in zip(axes_m, panels):
        for method, label, marker in method_styles:
            sub = status_df[status_df["method"] == method].sort_values("K")
            if sub.empty:
                continue
            ax.plot(sub["K"], sub[metric_col], marker=marker, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("K")
        ax.set_ylabel(ylab)
        ax.grid(True, which="both", alpha=0.3)
    handles, labels = axes_m[0].get_legend_handles_labels()
    if handles:
        fig_m.legend(handles, labels, loc="upper center", ncol=3)
    fig_m.tight_layout(rect=[0, 0, 1, 0.90])
    fig_m.savefig(OUT_DIR / "backward_metrics_k_log2_v3_with_gemini.png", dpi=180)
    plt.close(fig_m)

    # Plot 2: per-property MAE, single horizontal row like v2
    props = ["Tg", "FFV", "Tc", "Density", "Rg"]
    fig, axes = plt.subplots(1, len(props), figsize=(20, 3.8), squeeze=False)
    axes = axes[0]
    for i, prop in enumerate(props):
        ax = axes[i]
        sub = mae_df[mae_df["property"] == prop]
        for method, label, marker in [
            ("oracle_guided_search", "Oracle-guided", "o"),
            ("ours_prop_to_struct", "Ours", "s"),
            ("gemini_inverse", "Gemini", "^"),
        ]:
            m = sub[sub["method"] == method].sort_values("K")
            if m.empty:
                continue
            ax.plot(m["K"], m["mae"], marker=marker, label=label)
        ax.set_xscale("log", base=2)
        ax.set_title(prop, fontsize=10, pad=6)
        ax.set_xlabel("K")
        ax.set_ylabel("MAE ↓")
        ax.grid(True, which="both", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        # Move legend down to avoid overlap with title (no extra canvas space).
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT_DIR / "backward_property_mae_k_log2_v3_with_gemini.png", dpi=180)
    plt.close(fig)

    print("[done] wrote backward v3 with Gemini artifacts")


if __name__ == "__main__":
    main()
