#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser
from contextlib import contextmanager
import csv
import fcntl
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SHARED = ROOT / "shared"
for path in (SRC, SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serve_shared_webapp import LocalModelService, PredictRequest, PropertyInput, _smiles_from_representation


CHECKPOINT = (
    ROOT
    / "shared"
    / "outputs"
    / "ablation_crosstask"
    / "D_t5pretrain"
    / "best.pt"
)
INPUT_CSV = ROOT / "inference" / "struct_to_prop" / "opc_eval.csv"
OUTPUT_JSONL = Path(__file__).with_name("opc_eval_latest5m_prop_to_struct_generations.jsonl")
OUTPUT_CSV = Path(__file__).with_name("opc_eval_latest5m_prop_to_struct_generations.csv")
OUTPUT_JSON = Path(__file__).with_name("opc_eval_latest5m_prop_to_struct_summary.json")
K_VALUES = list(range(4, 513, 4))
CSV_COLUMNS = ["id", "sample_idx", "source_smiles", "Tg", "rho", "generated_pselfies", "generated_psmiles"]


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output-jsonl", type=Path, default=OUTPUT_JSONL)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    return parser.parse_args()


def _build_properties(row: pd.Series) -> list[PropertyInput]:
    items: list[PropertyInput] = []
    if pd.notna(row["Tg"]):
        items.append(PropertyInput(name="Tg", value=float(row["Tg"]), units="K"))
    if pd.notna(row["Density"]):
        items.append(PropertyInput(name="rho", value=float(row["Density"]), units="g/cm3"))
    return items


def _extract_structure(parsed_output: dict) -> dict[str, str | None]:
    canonical = parsed_output.get("canonical_structure") or {}
    pselfies = canonical.get("pselfies")
    return {
        "pselfies": pselfies,
        "psmiles": (
            _smiles_from_representation(pselfies, "pselfies")
            if pselfies
            else canonical.get("psmiles")
        ),
    }


@contextmanager
def _locked_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0, os.SEEK_END)
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _append_jsonl_record(path: Path, record: dict[str, object]) -> None:
    with _locked_file(path) as handle:
        handle.write(json.dumps(record) + "\n")


def _append_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with _locked_file(path) as handle:
        write_header = handle.tell() == 0
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be at least 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, num_shards)")

    frame = pd.read_csv(INPUT_CSV)
    subset = frame.loc[frame[["Tg", "Density"]].notna().any(axis=1), ["id", "SMILES", "Tg", "Density"]].copy()
    subset = subset.reset_index(drop=True)
    subset = subset.iloc[args.shard_index :: args.num_shards].reset_index(drop=True)

    service = LocalModelService(CHECKPOINT)
    service._load_if_needed()
    flat_rows: list[dict[str, object]] = []

    for row in subset.itertuples(index=False):
        properties = _build_properties(pd.Series({"Tg": row.Tg, "Density": row.Density}))
        request = PredictRequest(
            task_type="PROP_TO_STRUCT",
            properties=properties,
            do_sample=True,
            temperature=0.9,
            top_p=0.9,
            top_k=0,
        )
        generations: list[dict[str, object]] = []
        csv_rows: list[dict[str, object]] = []
        for sample_idx in range(1, max(K_VALUES) + 1):
            with torch.inference_mode():
                response = service.predict(request)
            structure = _extract_structure(response.parsed_output)
            generations.append(
                {
                    "sample_idx": sample_idx,
                    "raw_output": response.raw_output,
                    "pselfies": structure["pselfies"],
                    "psmiles": structure["psmiles"],
                }
            )
            row_record = {
                "id": int(row.id),
                "sample_idx": sample_idx,
                "source_smiles": row.SMILES,
                "Tg": None if pd.isna(row.Tg) else float(row.Tg),
                "rho": None if pd.isna(row.Density) else float(row.Density),
                "generated_pselfies": structure["pselfies"],
                "generated_psmiles": structure["psmiles"],
            }
            flat_rows.append(row_record)
            csv_rows.append(row_record)
        record = {
            "id": int(row.id),
            "source_smiles": row.SMILES,
            "conditioning": {
                "Tg": None if pd.isna(row.Tg) else float(row.Tg),
                "rho": None if pd.isna(row.Density) else float(row.Density),
            },
            "k_values": K_VALUES,
            "deterministic": False,
            "generations": generations,
        }
        _append_jsonl_record(args.output_jsonl, record)
        _append_csv_rows(args.output_csv, csv_rows)
        print(
            json.dumps(
                {
                    "id": int(row.id),
                    "shard_index": args.shard_index,
                    "num_conditioning_properties": len(properties),
                    "generated": len(generations),
                }
            ),
            flush=True,
        )

    summary = {
        "checkpoint": str(CHECKPOINT),
        "device": str(service.device),
        "input_csv": str(INPUT_CSV),
        "output_jsonl": str(args.output_jsonl),
        "output_csv": str(args.output_csv),
        "num_rows": int(len(subset)),
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "num_tg_rows": int(subset["Tg"].notna().sum()),
        "num_density_rows": int(subset["Density"].notna().sum()),
        "num_rows_with_both": int(subset[["Tg", "Density"]].notna().all(axis=1).sum()),
        "k_values": K_VALUES,
        "samples_per_row": max(K_VALUES),
        "deterministic": False,
        "sampling": {
            "do_sample": True,
            "temperature": 0.9,
            "top_p": 0.9,
            "top_k": 0,
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
