#!/usr/bin/env python3
"""Oracle-guided random search baseline (best-of-K) for inverse design.

Given a set of target property vectors (e.g., rows from OPC eval with >=2 labeled properties),
this script samples K candidate polymers from a large structure library (polyOne parquet shards),
uses pretrained Fingerprint+RF models as an *oracle* to predict properties for each candidate,
and selects the candidate with the smallest distance to the target (best-of-K).

This is NOT a generative model; it's a screening / retrieval baseline:
  target properties -> sample K structures -> oracle-score -> pick best.

Typical usage (cluster paths from your setup):

  python oracle_guided_search_opc_parquet.py \
    --K 8 \
    --out_dir oracle_guided_search_out

(You can override defaults with flags; see --help.)

Outputs:
  - results.csv : per-target best candidate + oracle preds + errors
  - summary.json: aggregate stats (mean abs error per property, uniqueness, etc.)

Dependencies:
  - pandas, numpy, joblib, tqdm
  - pyarrow
  - RDKit
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import pyarrow.parquet as pq
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "pyarrow is required to read the polyOne parquet library. Install with: pip install pyarrow"
    ) from e

try:
    from rdkit import Chem, DataStructs
    from rdkit import RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "RDKit is required for fingerprinting. Ensure rdkit is installed in your environment."
    ) from e


# -----------------------------
# Helpers: column detection
# -----------------------------

_SMILES_CANDIDATES = [
    "SMILES",
    "smiles",
    "PSMILES",
    "psmiles",
    "pSMILES",
    "pSmiles",
    "p_smiles",
]


def detect_smiles_col(names: List[str]) -> Optional[str]:
    for c in _SMILES_CANDIDATES:
        if c in names:
            return c
    return None


# -----------------------------
# Fingerprint utilities (must match training)
# -----------------------------


def _try_mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    """Robust-ish RDKit parsing for polymer-ish SMILES."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol

    # Fallback: sometimes '*' as wildcard confuses downstream; replacing with [H] can help.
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
    """Returns (valid_smiles, X) where X aligns to valid_smiles."""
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


# -----------------------------
# Oracle loading
# -----------------------------


def _load_oracle_manifest(model_dir: Path) -> Dict:
    """Try to find training_manifest.json saved by rf_fingerprint_oracle_train.py."""
    candidates = [
        model_dir / "training_manifest.json",
        model_dir.parent / "training_manifest.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                pass
    return {}


def load_oracle_models(model_dir: Path) -> Tuple[Dict[str, object], int, int]:
    """Load rf_*.joblib models. Returns (models, radius, n_bits)."""
    if not model_dir.exists():
        raise FileNotFoundError(f"model_dir not found: {model_dir}")

    paths = sorted(model_dir.glob("rf_*.joblib"))
    if not paths:
        raise RuntimeError(f"No rf_*.joblib found in: {model_dir}")

    models: Dict[str, object] = {}
    for p in paths:
        prop = p.stem[len("rf_") :]
        models[prop] = joblib.load(p)

    manifest = _load_oracle_manifest(model_dir)
    rf_cfg = (manifest.get("rf_config") or {})
    radius = int(rf_cfg.get("radius", 2))
    n_bits = int(rf_cfg.get("n_bits", 2048))

    return models, radius, n_bits


# -----------------------------
# Candidate pool from parquet
# -----------------------------


def list_parquet_files(parquet_dir: Path) -> List[Path]:
    files = sorted([p for p in parquet_dir.glob("*.parquet") if p.is_file()])
    if not files:
        raise FileNotFoundError(f"No parquet files found under: {parquet_dir}")
    return files


def get_parquet_schema_names(path: Path) -> List[str]:
    pf = pq.ParquetFile(str(path))
    return pf.schema.names


def build_candidate_pool(
    parquet_dir: Path,
    smiles_col: str,
    pool_size: int,
    seed: int,
    cache_csv: Optional[Path] = None,
) -> List[str]:
    """Build a candidate SMILES pool by sampling proportionally from each parquet shard.

    Reads only the SMILES column. Memory usage stays bounded by reading one parquet file at a time.

    If cache_csv exists, load from it instead.
    """
    if cache_csv is not None and cache_csv.exists():
        df = pd.read_csv(cache_csv)
        if "SMILES" in df.columns:
            pool = df["SMILES"].astype(str).tolist()
        else:
            pool = df.iloc[:, 0].astype(str).tolist()
        pool = [s for s in pool if isinstance(s, str) and s.strip()]
        return pool

    parquet_files = list_parquet_files(parquet_dir)

    # Row counts
    row_counts: List[int] = []
    for p in parquet_files:
        pf = pq.ParquetFile(str(p))
        row_counts.append(int(pf.metadata.num_rows))

    total_rows = int(sum(row_counts))
    if total_rows <= 0:
        raise RuntimeError("Parquet library appears empty (0 rows).")

    if pool_size <= 0:
        raise ValueError("pool_size must be > 0")

    if pool_size > total_rows:
        pool_size = total_rows

    # Allocate sample count per file using fractional parts
    alloc_float = [pool_size * (rc / total_rows) for rc in row_counts]
    alloc = [int(np.floor(x)) for x in alloc_float]
    remainder = int(pool_size - sum(alloc))
    frac = np.array([af - a for af, a in zip(alloc_float, alloc)])

    order = np.argsort(-frac)  # descending fractional
    if remainder > 0:
        for idx in order[:remainder]:
            alloc[int(idx)] += 1

    if sum(alloc) != pool_size:
        alloc[-1] += pool_size - sum(alloc)

    pool: List[str] = []
    rng = np.random.default_rng(seed)

    for i, (p, n_take) in enumerate(tqdm(list(zip(parquet_files, alloc)), desc="Sampling candidate pool", total=len(parquet_files))):
        if n_take <= 0:
            continue

        table = pq.read_table(str(p), columns=[smiles_col])
        s = table.column(0).to_pandas()
        s = s.dropna()
        s = s.astype(str)
        s = s[s.str.len() > 0]
        if len(s) == 0:
            continue

        if n_take >= len(s):
            chosen = s.tolist()
        else:
            chosen = s.sample(n=n_take, random_state=int(seed + i)).tolist()

        pool.extend(chosen)

    rng.shuffle(pool)

    if cache_csv is not None:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"SMILES": pool}).to_csv(cache_csv, index=False)

    return pool


# -----------------------------
# Distance / scoring
# -----------------------------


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


def ensure_numeric_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# -----------------------------
# Main
# -----------------------------


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--targets_csv",
        default="/ocean/projects/cis260099p/smin1/opc_leakage_outputs_5m/opc_eval.csv",
        help="CSV with target rows (OPC eval). Must include SMILES + property columns.",
    )
    ap.add_argument(
        "--library_parquet_dir",
        default="/ocean/projects/cis260099p/smin1/polyone/oracle_guided_search_lib_5m/filtered_parquet_5m",
        help="Directory containing parquet shards for the search library.",
    )
    ap.add_argument(
        "--model_dir",
        default="/ocean/projects/cis260099p/smin1/RF/rf_oracle/models",
        help="Directory with RF oracle models rf_*.joblib (e.g., /ocean/projects/.../RF/rf_oracle/models).",
    )
    ap.add_argument(
        "--out_dir",
        default="oracle_guided_search_out",
        help="Output directory.",
    )

    # Sampling/search params
    ap.add_argument("--K", type=int, default=8, help="Number of candidates per target (best-of-K).")
    ap.add_argument("--min_props", type=int, default=2, help="Only run inverse targets with >= this many labeled properties.")
    ap.add_argument(
        "--pool_size",
        type=int,
        default=500_000,
        help="Size of candidate pool sampled from parquet library (reduces I/O). Increase up to 5M if memory allows.",
    )
    ap.add_argument(
        "--pool_cache_csv",
        default="/ocean/projects/cis260099p/smin1/RF/pool_cache/oracle_guided_search_pool500k.csv",
        help="Cache CSV for sampled pool (SMILES column). If the file exists, load it instead of re-sampling from parquet.",
    )
    ap.add_argument(
        "--oversample_factor",
        type=int,
        default=8,
        help="Sample K*factor SMILES then RDKit-filter to get K valid candidates. Increase if many library strings fail RDKit.",
    )
    ap.add_argument(
        "--max_resample_rounds",
        type=int,
        default=10,
        help="Max resampling rounds per target to accumulate K valid candidates.",
    )

    # Columns
    ap.add_argument("--targets_smiles_col", default="SMILES", help="SMILES column name in targets_csv.")
    ap.add_argument(
        "--library_smiles_col",
        default=None,
        help="SMILES column name in parquet library. If omitted, auto-detect from parquet schema.",
    )
    ap.add_argument("--id_col", default="id", help="Optional id column in targets_csv.")

    # Scoring
    ap.add_argument(
        "--normalize",
        action="store_true",
        help="If set, distance uses z-score-like normalization by per-property std from targets_csv.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    ap.add_argument(
        "--num_targets",
        type=int,
        default=None,
        help="Optional cap on number of target rows (debug).",
    )

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load oracle models and fingerprint config
    models, radius, n_bits = load_oracle_models(Path(args.model_dir))
    oracle_props = sorted(models.keys())
    print(f"[oracle] loaded {len(models)} models: {oracle_props}")
    print(f"[oracle] fingerprint: Morgan radius={radius}, n_bits={n_bits}")

    # Load targets
    df_t = pd.read_csv(args.targets_csv)
    if args.targets_smiles_col not in df_t.columns:
        raise ValueError(
            f"targets_smiles_col='{args.targets_smiles_col}' not found in {args.targets_csv}. Columns={list(df_t.columns)}"
        )

    # Determine usable properties = intersection(target columns, oracle models)
    usable_props = [p for p in oracle_props if p in df_t.columns]
    if not usable_props:
        raise RuntimeError(
            f"No oracle properties appear in targets_csv. Oracle has {oracle_props}, targets columns={list(df_t.columns)}"
        )

    df_t = ensure_numeric_cols(df_t, usable_props)

    # Filter targets by min_props
    prop_counts = df_t[usable_props].notna().sum(axis=1)
    df_t = df_t[prop_counts >= int(args.min_props)].copy()

    if args.num_targets is not None:
        df_t = df_t.head(int(args.num_targets)).copy()

    print(f"[targets] using {len(df_t)} rows with >= {args.min_props} labeled props")

    # Determine library SMILES column
    lib_dir = Path(args.library_parquet_dir)
    parquet_files = list_parquet_files(lib_dir)
    if args.library_smiles_col is None:
        schema_names = get_parquet_schema_names(parquet_files[0])
        detected = detect_smiles_col(schema_names)
        if detected is None:
            raise ValueError(
                f"Could not auto-detect SMILES column from parquet schema names: {schema_names}. "
                "Pass --library_smiles_col explicitly."
            )
        library_smiles_col = detected
        print(f"[library] auto-detected smiles column: {library_smiles_col}")
    else:
        library_smiles_col = args.library_smiles_col

    # Build candidate pool
    cache_csv = Path(args.pool_cache_csv) if args.pool_cache_csv else None
    pool = build_candidate_pool(
        parquet_dir=lib_dir,
        smiles_col=library_smiles_col,
        pool_size=int(args.pool_size),
        seed=int(args.seed),
        cache_csv=cache_csv,
    )

    if len(pool) < args.K:
        raise RuntimeError(f"Candidate pool too small ({len(pool)}) for K={args.K}.")
    print(f"[library] candidate pool size = {len(pool)}")

    # Scales for normalization (optional)
    scales = compute_scales(df_t, usable_props) if args.normalize else {p: 1.0 for p in usable_props}

    rng = np.random.default_rng(int(args.seed))

    results: List[Dict] = []
    skipped_no_valid = 0

    for _, row in tqdm(df_t.iterrows(), total=len(df_t), desc=f"Oracle-guided best-of-{args.K}"):
        props = [p for p in usable_props if pd.notna(row[p])]
        if len(props) < int(args.min_props):
            continue

        target_vals = np.array([float(row[p]) for p in props], dtype=float)
        scale_vec = np.array([float(scales.get(p, 1.0)) for p in props], dtype=float)
        scale_vec[~np.isfinite(scale_vec)] = 1.0
        scale_vec[scale_vec <= 1e-12] = 1.0

        cand_smiles_valid: List[str] = []
        X_valid_parts: List[np.ndarray] = []

        rounds = 0
        while len(cand_smiles_valid) < int(args.K) and rounds < int(args.max_resample_rounds):
            rounds += 1
            n_draw = int(args.K) * int(args.oversample_factor)
            replace = n_draw > len(pool)
            drawn = rng.choice(pool, size=n_draw, replace=replace).tolist()

            v_smiles, X = featurize_smiles_list(drawn, radius=radius, n_bits=n_bits)
            if len(v_smiles) == 0:
                continue

            cand_smiles_valid.extend(v_smiles)
            X_valid_parts.append(X)

        if len(cand_smiles_valid) < int(args.K):
            skipped_no_valid += 1
            continue

        cand_smiles_valid = cand_smiles_valid[: int(args.K)]
        Xv = np.vstack(X_valid_parts)[: int(args.K), :]

        pred_mat = np.zeros((int(args.K), len(props)), dtype=float)
        for j, p in enumerate(props):
            pred_mat[:, j] = models[p].predict(Xv)

        abs_err = np.abs(pred_mat - target_vals[None, :])
        if args.normalize:
            dist = np.mean(abs_err / scale_vec[None, :], axis=1)
        else:
            dist = np.mean(abs_err, axis=1)

        best_i = int(np.argmin(dist))

        rec: Dict[str, object] = {
            "K": int(args.K),
            "min_props": int(args.min_props),
            "props_used": ",".join(props),
            "distance": float(dist[best_i]),
            "best_smiles": cand_smiles_valid[best_i],
            "n_valid_candidates": int(args.K),
        }

        if args.id_col in df_t.columns:
            rec["target_id"] = row[args.id_col]
        rec["target_smiles"] = row[args.targets_smiles_col]

        for j, p in enumerate(props):
            rec[f"target_{p}"] = float(target_vals[j])
            rec[f"pred_{p}"] = float(pred_mat[best_i, j])
            rec[f"abs_err_{p}"] = float(abs_err[best_i, j])

        results.append(rec)

    df_out = pd.DataFrame(results)
    out_csv = out_dir / "results.csv"
    df_out.to_csv(out_csv, index=False)

    summary: Dict[str, object] = {
        "targets_csv": os.path.abspath(args.targets_csv),
        "library_parquet_dir": os.path.abspath(args.library_parquet_dir),
        "model_dir": os.path.abspath(args.model_dir),
        "K": int(args.K),
        "min_props": int(args.min_props),
        "normalize": bool(args.normalize),
        "pool_size": int(len(pool)),
        "oversample_factor": int(args.oversample_factor),
        "max_resample_rounds": int(args.max_resample_rounds),
        "n_targets_input": int(len(df_t)),
        "n_targets_scored": int(len(df_out)),
        "n_targets_skipped_no_valid": int(skipped_no_valid),
        "uniqueness": float(df_out["best_smiles"].nunique() / max(len(df_out), 1)) if len(df_out) else float("nan"),
    }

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

    summary["per_property_abs_error"] = per_prop

    if len(df_out) > 0:
        d = pd.to_numeric(df_out["distance"], errors="coerce")
        d = d[np.isfinite(d)]
        summary["distance_mean"] = float(d.mean()) if len(d) else float("nan")
        summary["distance_median"] = float(d.median()) if len(d) else float("nan")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nWrote: {out_csv}")
    print(f"Wrote: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
