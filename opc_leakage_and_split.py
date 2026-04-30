#!/usr/bin/env python3
"""
OPC leakage check + split generator.

Goal:
- Prevent data leakage when evaluating on OPC by removing any OPC rows whose polymer-structure string
  appears in (a) your training corpora (polyOne subset), (b) baselines' training corpora (e.g., PI1M for PolyTAO,
  Unified_ML4Polymers for PolyNC), or (c) any other external pools (e.g., MD-simulated polymers).

Key idea:
- Compute a "structure key" for each polymer string, then do set-intersection to find overlaps.
- This script defaults to a conservative key: normalized raw string (strip whitespace).
  If you can canonicalize reliably (RDKit, or polymer-specific canon), plug it into `make_key`.

Usage:
    python opc_leakage_and_split.py --config leakage_config.json

Outputs:
- overlap_report.json
- opc_train_filtered.csv
- opc_oracle_train.csv / opc_oracle_val.csv / opc_eval.csv
"""

from __future__ import annotations
import argparse, json, os, glob, hashlib
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd
import numpy as np

DEFAULT_SMILES_COL_CANDIDATES = [
    "SMILES","smiles","pSMILES","psmiles","PSMILES","P_SMILES","p_smiles",
    "PSELFIES","pselfies","SELFIES","selfies",
    "structure","polymer","polymer_smiles"
]

def normalize_string(s: str) -> str:
    # Conservative normalization: whitespace + surrounding quotes
    x = str(s).strip().strip('"').strip("'")
    # Unified_ML4Polymers prompt-style rows often embed the structure as:
    # "Predict ... SMILES: <polymer-string>"
    if "SMILES:" in x:
        x = x.rsplit("SMILES:", 1)[-1].strip()
    elif "smiles:" in x:
        x = x.rsplit("smiles:", 1)[-1].strip()
    return x

def make_key(s: str) -> str:
    """
    Structure key used for overlap detection.

    Default: sha1(normalized raw string).
    You can replace this with RDKit canonical SMILES if polymer strings are RDKit-parseable,
    or add additional keys (raw + canonical).
    """
    x = normalize_string(s)
    return hashlib.sha1(x.encode("utf-8")).hexdigest()

def pick_smiles_column(df: pd.DataFrame, preferred: Optional[str]=None) -> str:
    if preferred and preferred in df.columns:
        return preferred
    for c in DEFAULT_SMILES_COL_CANDIDATES:
        if c in df.columns:
            return c
    # Fall back: first column
    return df.columns[0]

def iter_structure_strings_from_txt(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = normalize_string(line)
            if s:
                yield s

def iter_structure_strings_from_parquet(path: str, smiles_col: Optional[str]=None) -> Iterable[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError("pyarrow is required to read parquet files.") from e

    pf = pq.ParquetFile(path)
    all_cols = pf.schema.names
    col = smiles_col if smiles_col in all_cols else None
    if col is None:
        for c in DEFAULT_SMILES_COL_CANDIDATES:
            if c in all_cols:
                col = c
                break
    if col is None:
        raise ValueError(f"No structure column found in parquet: {path}")

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=[col])
        arr = tbl.column(0).to_pylist()
        for s in arr:
            if s is not None:
                yield str(s)

def iter_structure_strings_from_path(path: str, smiles_col: Optional[str]=None) -> Iterable[str]:
    """
    Yield structure strings from:
      - a .csv file
      - a directory containing .csv files (recursively)

    For very large files, this reads in chunks.
    """
    if os.path.isdir(path):
        patterns = ("*.csv", "*.txt", "*.parquet")
        for pat in patterns:
            for fp in glob.glob(os.path.join(path, "**", pat), recursive=True):
                yield from iter_structure_strings_from_path(fp, smiles_col=smiles_col)
        return

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        # Chunked read for safety
        for chunk in pd.read_csv(path, chunksize=200_000):
            col = pick_smiles_column(chunk, preferred=smiles_col)
            for s in chunk[col].dropna().astype(str).tolist():
                yield s
        return

    if ext == ".txt":
        yield from iter_structure_strings_from_txt(path)
        return

    if ext == ".parquet":
        yield from iter_structure_strings_from_parquet(path, smiles_col=smiles_col)
        return

    # Unsupported file type: skip silently for flexible directory scanning.
    return

def load_key_set(name: str, path: str, smiles_col: Optional[str]=None, limit: Optional[int]=None) -> Set[str]:
    keys: Set[str] = set()
    n = 0
    for s in iter_structure_strings_from_path(path, smiles_col=smiles_col):
        keys.add(make_key(s))
        n += 1
        if limit is not None and n >= limit:
            break
    return keys

def compute_overlaps(df: pd.DataFrame, smiles_col: str, external_sets: Dict[str, Set[str]]
                     ) -> Tuple[Dict[str, Dict[str, object]], np.ndarray]:
    keys = df[smiles_col].astype(str).map(make_key)
    overlaps: Dict[str, Dict[str, object]] = {}
    overlap_any = np.zeros(len(df), dtype=bool)
    for name, keyset in external_sets.items():
        if not keyset:
            overlaps[name] = {"overlap_rows": 0, "note": "skipped or empty"}
            continue
        is_overlap = keys.isin(keyset).to_numpy()
        overlaps[name] = {"overlap_rows": int(is_overlap.sum())}
        overlap_any |= is_overlap
    return overlaps, overlap_any

def stratified_split_opc(df: pd.DataFrame, label_cols: List[str], seed: int,
                         oracle_train_ratio: float, oracle_val_ratio: float, eval_ratio: float
                         ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assert abs((oracle_train_ratio + oracle_val_ratio + eval_ratio) - 1.0) < 1e-6
    # Create strata by label-availability mask; merge rare masks to avoid stratify failure.
    mask = df[label_cols].notna().astype(int).astype(str).agg("".join, axis=1)
    counts = mask.value_counts()
    strata = mask.where(mask.map(counts) >= 5, "rare")

    from sklearn.model_selection import StratifiedShuffleSplit

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=eval_ratio, random_state=seed)
    train_val_idx, eval_idx = next(sss1.split(df, strata))
    df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
    df_eval = df.iloc[eval_idx].reset_index(drop=True)

    # Split remaining into oracle_train and oracle_val
    remaining = 1.0 - eval_ratio
    val_frac_of_remaining = oracle_val_ratio / remaining
    mask_tv = df_train_val[label_cols].notna().astype(int).astype(str).agg("".join, axis=1)
    counts_tv = mask_tv.value_counts()
    strata_tv = mask_tv.where(mask_tv.map(counts_tv) >= 5, "rare")

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_of_remaining, random_state=seed)
    train_idx, val_idx = next(sss2.split(df_train_val, strata_tv))
    df_oracle_train = df_train_val.iloc[train_idx].reset_index(drop=True)
    df_oracle_val = df_train_val.iloc[val_idx].reset_index(drop=True)

    return df_oracle_train, df_oracle_val, df_eval

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to JSON config.")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    out_dir = cfg.get("out_dir", "opc_leakage_outputs")
    os.makedirs(out_dir, exist_ok=True)

    opc_cfg = cfg["opc"]
    opc_train_path = opc_cfg["train_csv"]
    opc_public_path = opc_cfg.get("public_csv")
    opc_private_path = opc_cfg.get("private_csv")
    opc_smiles_col = opc_cfg.get("smiles_col", "SMILES")

    label_cols = opc_cfg.get("label_cols", ["Tg","FFV","Tc","Density","Rg"])

    opc_train = pd.read_csv(opc_train_path)
    opc_train_smiles_col = pick_smiles_column(opc_train, preferred=opc_smiles_col)

    # Build external key sets
    external_sets: Dict[str, Set[str]] = {}
    for ext in cfg.get("externals", []):
        name = ext["name"]
        path = ext["path"]
        col = ext.get("smiles_col")
        limit = ext.get("limit")  # optional for debugging
        try:
            external_sets[name] = load_key_set(name, path, smiles_col=col, limit=limit)
        except FileNotFoundError:
            external_sets[name] = set()
            print(f"[WARN] External dataset not found: {name} -> {path} (skipping)")

    # Train: compute overlaps + filter
    train_overlaps, train_overlap_any = compute_overlaps(opc_train, opc_train_smiles_col, external_sets)
    opc_filtered = opc_train.loc[~train_overlap_any].reset_index(drop=True)

    # Public/private: compute overlaps only (no filtering output file)
    public_stats = None
    if opc_public_path and os.path.exists(opc_public_path):
        opc_public = pd.read_csv(opc_public_path)
        opc_public_smiles_col = pick_smiles_column(opc_public, preferred=opc_smiles_col)
        public_overlaps, public_overlap_any = compute_overlaps(opc_public, opc_public_smiles_col, external_sets)
        public_stats = {
            "path": opc_public_path,
            "rows_total": int(len(opc_public)),
            "smiles_col": opc_public_smiles_col,
            "rows_with_overlap": int(public_overlap_any.sum()),
            "overlaps_vs_externals": public_overlaps,
        }

    private_stats = None
    if opc_private_path and os.path.exists(opc_private_path):
        opc_private = pd.read_csv(opc_private_path)
        opc_private_smiles_col = pick_smiles_column(opc_private, preferred=opc_smiles_col)
        private_overlaps, private_overlap_any = compute_overlaps(opc_private, opc_private_smiles_col, external_sets)
        private_stats = {
            "path": opc_private_path,
            "rows_total": int(len(opc_private)),
            "smiles_col": opc_private_smiles_col,
            "rows_with_overlap": int(private_overlap_any.sum()),
            "overlaps_vs_externals": private_overlaps,
        }

    # Split
    split_cfg = cfg.get("split", {"seed": 2026, "oracle_train": 0.8, "oracle_val": 0.1, "eval": 0.1})
    seed = int(split_cfg.get("seed", 2026))
    r_train = float(split_cfg.get("oracle_train", 0.8))
    r_val = float(split_cfg.get("oracle_val", 0.1))
    r_eval = float(split_cfg.get("eval", 0.1))

    df_oracle_train, df_oracle_val, df_eval = stratified_split_opc(
        opc_filtered, label_cols=label_cols, seed=seed,
        oracle_train_ratio=r_train, oracle_val_ratio=r_val, eval_ratio=r_eval
    )

    def label_counts(df: pd.DataFrame) -> Dict[str, int]:
        return {c: int(df[c].notna().sum()) for c in label_cols if c in df.columns}

    report = {
        "opc_train_path": opc_train_path,
        "opc_rows_total": int(len(opc_train)),
        "opc_rows_filtered": int(len(opc_filtered)),
        "opc_smiles_col": opc_train_smiles_col,
        "label_cols": label_cols,
        "split": {"seed": seed, "oracle_train": r_train, "oracle_val": r_val, "eval": r_eval},
        "overlaps_vs_externals": train_overlaps,
        "opc_public_overlap_only": public_stats,
        "opc_private_overlap_only": private_stats,
        "split_row_counts": {
            "oracle_train": int(len(df_oracle_train)),
            "oracle_val": int(len(df_oracle_val)),
            "eval": int(len(df_eval)),
        },
        "split_label_counts": {
            "oracle_train": label_counts(df_oracle_train),
            "oracle_val": label_counts(df_oracle_val),
            "eval": label_counts(df_eval),
        }
    }

    # Save outputs
    with open(os.path.join(out_dir, "overlap_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    opc_filtered.to_csv(os.path.join(out_dir, "opc_train_filtered.csv"), index=False)
    df_oracle_train.to_csv(os.path.join(out_dir, "opc_oracle_train.csv"), index=False)
    df_oracle_val.to_csv(os.path.join(out_dir, "opc_oracle_val.csv"), index=False)
    df_eval.to_csv(os.path.join(out_dir, "opc_eval.csv"), index=False)

    print(f"[OK] Wrote outputs to: {out_dir}")

if __name__ == "__main__":
    main()
