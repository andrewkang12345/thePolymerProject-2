#!/usr/bin/env python3
"""Plot oracle-guided K sweep metrics from INDEX.tsv + per-K summary.json."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def rebuild_index_tsv(sweep_dir: Path) -> Path:
    """Rewrite INDEX.tsv from K*/summary.json (same columns as oracle_guided_search_k_sweep.sbatch)."""
    rows = []
    for d in sorted(sweep_dir.glob("K*/")):
        if not d.is_dir():
            continue
        summ_path = d / "summary.json"
        if not summ_path.exists():
            continue
        s = json.loads(summ_path.read_text())
        k = int(d.name[1:])
        rows.append(
            {
                "K": k,
                "subdir": d.name,
                "results_csv": str((d / "results.csv").resolve()),
                "n_targets_scored": s.get("n_targets_scored"),
                "n_targets_skipped_no_valid": s.get("n_targets_skipped_no_valid"),
                "distance_mean": s.get("distance_mean"),
                "distance_median": s.get("distance_median"),
                "uniqueness": s.get("uniqueness"),
            }
        )
    rows.sort(key=lambda r: r["K"])
    index_path = sweep_dir / "INDEX.tsv"
    if not rows:
        raise SystemExit(f"No K*/summary.json under {sweep_dir}")
    with index_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return index_path


def load_per_property_rows(sweep_dir: Path) -> pd.DataFrame:
    rows = []
    for summ in sorted(sweep_dir.glob("K*/summary.json")):
        k = int(summ.parent.name[1:])
        data = json.loads(summ.read_text())
        for prop, stats in (data.get("per_property_abs_error") or {}).items():
            rows.append(
                {
                    "K": k,
                    "property": prop,
                    "mean_abs_err": stats.get("mean_abs_err"),
                    "n": stats.get("n"),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sweep_dir",
        type=Path,
        required=True,
        help="Run directory containing INDEX.tsv and K*/summary.json",
    )
    ap.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Regenerate INDEX.tsv from K*/summary.json before plotting (use after adding a new K*)",
    )
    args = ap.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    if not sweep_dir.is_dir():
        raise SystemExit(f"Not a directory: {sweep_dir}")

    index_path = sweep_dir / "INDEX.tsv"
    if args.rebuild_index:
        index_path = rebuild_index_tsv(sweep_dir)
        n_runs = sum(1 for _ in sweep_dir.glob("K*/summary.json"))
        print(f"[OK] Rebuilt {index_path} ({n_runs} K*/summary.json)")
    elif not index_path.exists():
        raise SystemExit(f"Missing {index_path} (pass --rebuild-index to create from K*/summary.json)")

    df = pd.read_csv(index_path, sep="\t")
    df = df.sort_values("K")

    pp = load_per_property_rows(sweep_dir)
    if pp.empty:
        raise SystemExit("No per-property rows loaded from K*/summary.json")

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 11,
        }
    )

    # --- Figure 1: distance + uniqueness ---
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ks = df["K"].to_numpy()

    ax1.plot(ks, df["distance_mean"], "o-", label="distance mean", color="#1f77b4")
    ax1.plot(ks, df["distance_median"], "s--", label="distance median", color="#ff7f0e")
    ax1.set_xlabel("K (candidates per target)")
    ax1.set_ylabel("Mean abs error (unweighted across labels)")
    ax1.set_title("Oracle match vs pool draw size")
    ax1.set_xscale("log", base=2)
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend(loc="upper right")

    ax2.plot(ks, df["uniqueness"], "o-", color="#2ca02c")
    ax2.set_xlabel("K (candidates per target)")
    ax2.set_ylabel("Uniqueness (unique best_smiles / n)")
    ax2.set_ylim(0.95, 1.01)
    ax2.set_xscale("log", base=2)
    ax2.set_title("Best-structure uniqueness")
    ax2.grid(True, which="both", alpha=0.35)

    fig1.suptitle(f"K sweep — {sweep_dir.name}", fontsize=12, y=1.02)
    fig1.tight_layout()
    out1 = sweep_dir / "plot_k_vs_distance_uniqueness.png"
    fig1.savefig(out1, bbox_inches="tight")
    plt.close(fig1)

    # --- Figure 2: per-property mean abs err vs K (exclude Tg from main axis scale) ---
    props_main = [p for p in sorted(pp["property"].unique()) if p != "Tg"]
    fig2, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for prop in props_main:
        sub = pp[pp["property"] == prop].sort_values("K")
        axes[0].plot(sub["K"], sub["mean_abs_err"], "o-", label=prop)
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Mean |error| (oracle vs target)")
    axes[0].set_title("Per-property (excluding Tg)")
    axes[0].set_xscale("log", base=2)
    axes[0].legend(loc="best", fontsize=9)
    axes[0].grid(True, which="both", alpha=0.35)

    sub_tg = pp[pp["property"] == "Tg"].sort_values("K")
    if not sub_tg.empty:
        axes[1].plot(sub_tg["K"], sub_tg["mean_abs_err"], "o-", color="#d62728")
        axes[1].set_xlabel("K")
        axes[1].set_ylabel("Mean |error|")
        axes[1].set_title("Tg only (n targets with Tg label is small)")
        axes[1].set_xscale("log", base=2)
        axes[1].grid(True, which="both", alpha=0.35)

    fig2.suptitle(f"Per-property MAE vs K — {sweep_dir.name}", fontsize=12, y=1.02)
    fig2.tight_layout()
    out2 = sweep_dir / "plot_k_vs_per_property_mae.png"
    fig2.savefig(out2, bbox_inches="tight")
    plt.close(fig2)

    print(f"[OK] Wrote {out1}")
    print(f"[OK] Wrote {out2}")


if __name__ == "__main__":
    main()
