#!/usr/bin/env python3
"""
Score Gemini inverse candidates with the same RF oracle as oracle_guided_search_opc_parquet.py,
pick best-of-K per OPC target, and compare aggregate metrics to oracle_guided_search_k_sweep INDEX.

Input: gemini_opc_sanitycheck.py --mode inverse output (results.csv with gemini_json.candidates).

Outputs (under --out_dir):
  - results.csv       : per-target best candidate + oracle preds (columns aligned with k_sweep results.csv)
  - summary.json      : distance_mean/median, per-property MAE, uniqueness, etc.
  - compare_k_sweep.tsv / .json : side-by-side with INDEX.tsv rows + Gemini_BoK row
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs
    from rdkit import RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
except Exception as e:  # pragma: no cover
    raise RuntimeError("RDKit is required.") from e


def _try_mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol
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


def featurize_smiles_list(
    smiles_list: List[str],
    radius: int,
    n_bits: int,
) -> Tuple[List[str], np.ndarray]:
    feats: List[np.ndarray] = []
    valids: List[str] = []
    for smi in smiles_list:
        fp = morgan_fp_bitvect(smi, radius=radius, n_bits=n_bits)
        if fp is None:
            continue
        valids.append(smi)
        feats.append(fp)
    if not feats:
        return [], np.zeros((0, n_bits), dtype=np.uint8)
    return valids, np.vstack(feats).astype(np.uint8, copy=False)


def _load_oracle_manifest(model_dir: Path) -> Dict[str, Any]:
    for p in (model_dir / "training_manifest.json", model_dir.parent / "training_manifest.json"):
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                pass
    return {}


def load_oracle_models(model_dir: Path) -> Tuple[Dict[str, object], int, int]:
    paths = sorted(model_dir.glob("rf_*.joblib"))
    if not paths:
        raise RuntimeError(f"No rf_*.joblib in {model_dir}")
    models: Dict[str, object] = {}
    for p in paths:
        prop = p.stem[len("rf_") :]
        models[prop] = joblib.load(p)
    manifest = _load_oracle_manifest(model_dir)
    rf_cfg = manifest.get("rf_config") or {}
    radius = int(rf_cfg.get("radius", 2))
    n_bits = int(rf_cfg.get("n_bits", 2048))
    return models, radius, n_bits


def compute_scales(df_targets: pd.DataFrame, props: List[str]) -> Dict[str, float]:
    scales: Dict[str, float] = {}
    for p in props:
        if p not in df_targets.columns:
            continue
        s = pd.to_numeric(df_targets[p], errors="coerce")
        v = float(s.std(skipna=True))
        if not np.isfinite(v) or v <= 1e-12:
            v = 1.0
        scales[p] = v
    return scales


def dedupe_gemini_results(df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:
    """Keep last row per id among rows with non-empty gemini_json."""
    df = df.copy()
    gj = df.get("gemini_json", pd.Series([""] * len(df))).fillna("").astype(str).str.strip()
    df = df.loc[gj != ""].copy()
    if df.empty:
        return df
    return df.drop_duplicates(subset=[id_col], keep="last").reset_index(drop=True)


def parse_candidates(gemini_json: str) -> List[str]:
    d = json.loads(gemini_json)
    c = d.get("candidates")
    if not isinstance(c, list):
        return []
    return [str(x).strip() for x in c if str(x).strip()]


def build_compare_table(
    gemini_label: str,
    gemini_summary: Dict[str, Any],
    index_tsv: Path,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if index_tsv.is_file():
        idx = pd.read_csv(index_tsv, sep="\t")
        for _, r in idx.iterrows():
            rows.append(
                {
                    "method": f"oracle_parquet_K{int(r['K'])}",
                    "K": int(r["K"]),
                    "n_targets_scored": int(r.get("n_targets_scored", np.nan)),
                    "distance_mean": float(r["distance_mean"]),
                    "distance_median": float(r["distance_median"]),
                    "uniqueness": float(r.get("uniqueness", np.nan)),
                }
            )
    rows.append(
        {
            "method": gemini_label,
            "K": gemini_summary.get("K"),
            "n_targets_scored": gemini_summary.get("n_targets_scored"),
            "distance_mean": gemini_summary.get("distance_mean"),
            "distance_median": gemini_summary.get("distance_median"),
            "uniqueness": gemini_summary.get("uniqueness"),
        }
    )
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gemini_results_csv",
        default="/ocean/projects/cis260099p/smin1/gemini/gemini_inverse_opc56_nr4_t8192/results.csv",
        help="results.csv from gemini_opc_sanitycheck.py --mode inverse",
    )
    ap.add_argument(
        "--model_dir",
        default="/ocean/projects/cis260099p/smin1/RF/rf_oracle/models",
        help="RF oracle models (rf_*.joblib).",
    )
    ap.add_argument(
        "--out_dir",
        default="/ocean/projects/cis260099p/smin1/gemini/gemini_inverse_opc56_nr4_t8192/oracle_best_of_k",
        help="Output directory for scored results + comparison.",
    )
    ap.add_argument(
        "--k_sweep_index_tsv",
        default="/ocean/projects/cis260099p/smin1/RF/oracle_guided_search_k_sweep/k_sweep_seed42_20260426_j40301809/INDEX.tsv",
        help="INDEX.tsv from oracle_guided_search_k_sweep (optional; skip compare if missing).",
    )
    ap.add_argument(
        "--compare_label",
        default="Gemini_inverse_Bo4",
        help="Label for the Gemini row in compare tables.",
    )
    ap.add_argument(
        "--normalize",
        action="store_true",
        help="If set, mean abs error per prop is divided by std of that prop on the scored target rows.",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models, radius, n_bits = load_oracle_models(Path(args.model_dir))
    oracle_props = sorted(models.keys())
    print(f"[oracle] loaded {len(models)} models: {oracle_props} (Morgan r={radius}, n_bits={n_bits})")

    df = pd.read_csv(args.gemini_results_csv)
    if "id" not in df.columns:
        raise ValueError(f"Expected 'id' column in {args.gemini_results_csv}")
    n_raw = len(df)
    df = dedupe_gemini_results(df, "id")
    print(f"[gemini] rows raw={n_raw}, deduped with non-empty gemini_json: {len(df)}")

    scales_source = df.copy()
    for p in oracle_props:
        col = f"true_{p}"
        if col in scales_source.columns:
            scales_source[p] = pd.to_numeric(scales_source[col], errors="coerce")

    results: List[Dict[str, Any]] = []
    skipped = 0

    for _, row in df.iterrows():
        tid = row["id"]
        target_smiles = str(row.get("smiles", "") or "")
        gj = str(row.get("gemini_json", "") or "").strip()
        if not gj:
            skipped += 1
            continue
        try:
            cands = parse_candidates(gj)
        except Exception:
            skipped += 1
            continue
        if not cands:
            skipped += 1
            continue

        labeled = [p.strip() for p in str(row.get("labeled_props", "") or "").split(",") if p.strip()]
        props = [p for p in labeled if p in models and f"true_{p}" in row.index]
        if len(props) < 2:
            props = [p for p in oracle_props if f"true_{p}" in row.index and pd.notna(row[f"true_{p}"])]
        props = sorted(set(props))
        if len(props) < 1:
            skipped += 1
            continue

        target_vals = np.array([float(row[f"true_{p}"]) for p in props], dtype=float)
        scales = compute_scales(scales_source, props) if args.normalize else {p: 1.0 for p in props}
        scale_vec = np.array([float(scales.get(p, 1.0)) for p in props], dtype=float)
        scale_vec[~np.isfinite(scale_vec)] = 1.0
        scale_vec[scale_vec <= 1e-12] = 1.0

        v_smiles, X = featurize_smiles_list(cands, radius=radius, n_bits=n_bits)
        n_valid = len(v_smiles)
        if n_valid == 0:
            skipped += 1
            continue

        pred_mat = np.zeros((n_valid, len(props)), dtype=float)
        for j, p in enumerate(props):
            pred_mat[:, j] = models[p].predict(X)

        abs_err = np.abs(pred_mat - target_vals[None, :])
        if args.normalize:
            dist = np.mean(abs_err / scale_vec[None, :], axis=1)
        else:
            dist = np.mean(abs_err, axis=1)
        best_i = int(np.argmin(dist))

        rec: Dict[str, Any] = {
            "K": len(cands),
            "min_props": 2,
            "props_used": ",".join(props),
            "distance": float(dist[best_i]),
            "best_smiles": v_smiles[best_i],
            "n_valid_candidates": n_valid,
            "target_id": tid,
            "target_smiles": target_smiles,
        }
        for p in oracle_props:
            tcol, pcol, acol = f"target_{p}", f"pred_{p}", f"abs_err_{p}"
            if p in props:
                j = props.index(p)
                rec[tcol] = float(target_vals[j])
                rec[pcol] = float(pred_mat[best_i, j])
                rec[acol] = float(abs_err[best_i, j])
            else:
                rec[tcol] = np.nan
                rec[pcol] = np.nan
                rec[acol] = np.nan
        results.append(rec)

    df_out = pd.DataFrame(results)
    if df_out.empty:
        print("ERROR: no scored rows; check gemini_results_csv.", flush=True)
        return 2

    out_csv = out_dir / "results.csv"
    df_out.to_csv(out_csv, index=False)

    per_prop: Dict[str, Dict[str, float]] = {}
    for p in oracle_props:
        col = f"abs_err_{p}"
        if col not in df_out.columns:
            continue
        s = pd.to_numeric(df_out[col], errors="coerce")
        s = s[np.isfinite(s)]
        if len(s) == 0:
            continue
        per_prop[p] = {
            "mean_abs_err": float(s.mean()),
            "median_abs_err": float(s.median()),
            "n": int(len(s)),
        }

    dcol = pd.to_numeric(df_out["distance"], errors="coerce")
    dcol = dcol[np.isfinite(dcol)]
    summary: Dict[str, Any] = {
        "gemini_results_csv": os.path.abspath(args.gemini_results_csv),
        "model_dir": os.path.abspath(args.model_dir),
        "K": int(df_out["K"].iloc[0]) if len(df_out) else None,
        "normalize": bool(args.normalize),
        "n_targets_input": int(len(df)),
        "n_targets_scored": int(len(df_out)),
        "n_targets_skipped": int(skipped),
        "uniqueness": float(df_out["best_smiles"].nunique() / max(len(df_out), 1)),
        "per_property_abs_error": per_prop,
        "distance_mean": float(dcol.mean()) if len(dcol) else float("nan"),
        "distance_median": float(dcol.median()) if len(dcol) else float("nan"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    idx_path = Path(args.k_sweep_index_tsv)
    cmp_df = build_compare_table(args.compare_label, summary, idx_path)
    cmp_tsv = out_dir / "compare_k_sweep.tsv"
    cmp_json = out_dir / "compare_k_sweep.json"
    cmp_df.to_csv(cmp_tsv, sep="\t", index=False)
    cmp_json.write_text(json.dumps(cmp_df.to_dict(orient="records"), indent=2))

    print(f"\nWrote: {out_csv}")
    print(f"Wrote: {out_dir / 'summary.json'}")
    print(f"Wrote: {cmp_tsv}")
    print(f"Wrote: {cmp_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
