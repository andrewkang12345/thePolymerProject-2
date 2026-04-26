#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SHARED = ROOT / "shared"
for path in (SRC, SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serve_shared_webapp import LocalModelService, PredictRequest, PropertyInput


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


def _build_properties(row: pd.Series) -> list[PropertyInput]:
    items: list[PropertyInput] = []
    if pd.notna(row["Tg"]):
        items.append(PropertyInput(name="Tg", value=float(row["Tg"]), units="K"))
    if pd.notna(row["Density"]):
        items.append(PropertyInput(name="rho", value=float(row["Density"]), units="g/cm3"))
    return items


def _extract_structure(parsed_output: dict) -> dict[str, str | None]:
    canonical = parsed_output.get("canonical_structure") or {}
    return {
        "pselfies": canonical.get("pselfies"),
        "psmiles": canonical.get("psmiles"),
    }


def main() -> int:
    frame = pd.read_csv(INPUT_CSV)
    subset = frame.loc[frame[["Tg", "Density"]].notna().any(axis=1), ["id", "SMILES", "Tg", "Density"]].copy()
    subset = subset.reset_index(drop=True)

    service = LocalModelService(CHECKPOINT)
    service._load_if_needed()
    flat_rows: list[dict[str, object]] = []

    with OUTPUT_JSONL.open("w", encoding="utf-8") as handle:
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
                flat_rows.append(
                    {
                        "id": int(row.id),
                        "sample_idx": sample_idx,
                        "source_smiles": row.SMILES,
                        "Tg": None if pd.isna(row.Tg) else float(row.Tg),
                        "rho": None if pd.isna(row.Density) else float(row.Density),
                        "generated_pselfies": structure["pselfies"],
                        "generated_psmiles": structure["psmiles"],
                    }
                )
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
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(
                json.dumps(
                    {
                        "id": int(row.id),
                        "num_conditioning_properties": len(properties),
                        "generated": len(generations),
                    }
                ),
                flush=True,
            )

    pd.DataFrame(flat_rows).to_csv(OUTPUT_CSV, index=False)
    summary = {
        "checkpoint": str(CHECKPOINT),
        "device": str(service.device),
        "input_csv": str(INPUT_CSV),
        "output_jsonl": str(OUTPUT_JSONL),
        "output_csv": str(OUTPUT_CSV),
        "num_rows": int(len(subset)),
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
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
