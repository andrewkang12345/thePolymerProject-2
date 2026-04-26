#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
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

from poly_any2any.data.normalization.models import PolymerExample, PropertySlot, PropertyType
from poly_any2any.serialization.structured import parse_model_outputs
from poly_any2any.tasks import MaskingConfig, build_task_instance
from serve_shared_webapp import LocalModelService


CHECKPOINT = (
    ROOT
    / "shared"
    / "outputs"
    / "train"
    / "polyany2any_shared_polyone5m_cached_dualinput_epoch2_ddp_4gpu_bs128"
    / "latest.pt"
)
INPUT_CSV = Path(__file__).with_name("opc_eval.csv")
OUTPUT_CSV = Path(__file__).with_name("opc_eval_latest5m_struct_to_prop_predictions.csv")
OUTPUT_JSON = Path(__file__).with_name("opc_eval_latest5m_struct_to_prop_metrics.json")
REQUESTED_PROPERTIES = [
    ("Tg", "Tg"),
    ("Density", "rho"),
]
BEST_OF_K = [1]
STAR_PATTERN = re.compile(r"(?<!\[)\*(?!\])")
OUTPUT_COLUMNS = ["id", "SMILES", "psmiles_input", "Tg", "Density", "pred_Tg", "pred_Density"]
PROPERTY_UNITS = {
    "Tg": "K",
    "Density": "g/cm3",
}


def _normalize_psmiles(text: str) -> str:
    return STAR_PATTERN.sub("[*]", text.strip())


def _rmse(y_true: list[float], y_pred: list[float]) -> float:
    mse = sum((truth - pred) ** 2 for truth, pred in zip(y_true, y_pred, strict=True)) / len(y_true)
    return math.sqrt(mse)


def _mae(y_true: list[float], y_pred: list[float]) -> float:
    return sum(abs(truth - pred) for truth, pred in zip(y_true, y_pred, strict=True)) / len(y_true)


def _r2(y_true: list[float], y_pred: list[float]) -> float:
    mean_true = sum(y_true) / len(y_true)
    ss_res = sum((truth - pred) ** 2 for truth, pred in zip(y_true, y_pred, strict=True))
    ss_tot = sum((truth - mean_true) ** 2 for truth in y_true)
    if ss_tot == 0:
        return float("nan")
    return 1.0 - (ss_res / ss_tot)


def _summarize_metric(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    return {
        "mae": _mae(y_true, y_pred),
        "rmse": _rmse(y_true, y_pred),
        "r2": _r2(y_true, y_pred),
    }


def _build_task(psmiles: str):
    example = PolymerExample(
        example_id="opc-eval",
        source_name="opc-eval",
        source_record_id="opc-eval",
        structure={"psmiles": psmiles, "pselfies": None},
        properties=[
            PropertySlot(
                property_name=model_name,
                property_type=PropertyType.continuous,
                value=0.0,
                units=PROPERTY_UNITS[csv_name],
            )
            for csv_name, model_name in REQUESTED_PROPERTIES
        ],
        task_candidates=["STRUCT_TO_PROP"],
    )
    masking = MaskingConfig(
        modality_dropout=0.0,
        property_dropout=0.0,
        structure_dropout=0.0,
        process_dropout=0.0,
        text_dropout=0.0,
    )
    return build_task_instance(
        example,
        task_type="STRUCT_TO_PROP",
        masking_config=masking,
        canonical_target="pselfies",
    )


def main() -> int:
    frame = pd.read_csv(INPUT_CSV)
    frame["psmiles_input"] = frame["SMILES"].map(_normalize_psmiles)

    service = LocalModelService(CHECKPOINT)
    service._load_if_needed()
    assert service.model is not None
    prediction_rows: list[dict[str, float | str | int | None]] = []
    tg_truth: list[float] = []
    tg_pred: list[float] = []
    density_truth: list[float] = []
    density_pred: list[float] = []

    for row in frame.itertuples(index=False):
        task = _build_task(row.psmiles_input)
        with torch.inference_mode():
            raw_output = service.model.path_a.generate_texts([task])[0]
        parsed = parse_model_outputs(raw_output)
        raw_by_name = {}
        for item in parsed.properties:
            if isinstance(item, dict):
                name = item.get("property_name")
                value = item.get("value")
            else:
                name = getattr(item, "property_name", None)
                value = getattr(item, "value", None)
            raw_by_name[name] = float(value) if value is not None else None
        by_name = {
            csv_name: (
                None
                if raw_by_name.get(model_name) is None
                else math.copysign(math.expm1(abs(raw_by_name[model_name])), raw_by_name[model_name])
            )
            for csv_name, model_name in REQUESTED_PROPERTIES
        }
        prediction_rows.append(
            {
                "id": row.id,
                "SMILES": row.SMILES,
                "psmiles_input": row.psmiles_input,
                "pred_Tg": by_name.get("Tg"),
                "pred_Density": by_name.get("Density"),
            }
        )
        if pd.notna(row.Tg) and by_name.get("Tg") is not None:
            tg_truth.append(float(row.Tg))
            tg_pred.append(float(by_name["Tg"]))
        if pd.notna(row.Density) and by_name.get("Density") is not None:
            density_truth.append(float(row.Density))
            density_pred.append(float(by_name["Density"]))

        prediction_frame = frame.merge(pd.DataFrame(prediction_rows), on=["id", "SMILES", "psmiles_input"], how="left")
    prediction_frame = prediction_frame[OUTPUT_COLUMNS]
    prediction_frame.to_csv(OUTPUT_CSV, index=False)

    if not tg_truth:
        raise RuntimeError("No valid Tg rows were available for evaluation.")

    tg_summary = _summarize_metric(tg_truth, tg_pred)
    density_summary = _summarize_metric(density_truth, density_pred) if density_truth else None
    metrics = {
        "checkpoint": str(CHECKPOINT),
        "device": str(service.device),
        "num_rows": int(len(frame)),
        "num_tg_eval_rows": int(len(tg_truth)),
        "num_density_eval_rows": int(len(density_truth)),
        "property_name_mapping": {csv_name: model_name for csv_name, model_name in REQUESTED_PROPERTIES},
        "best_of_k_tg": {
            str(k): dict(tg_summary)
            for k in BEST_OF_K
        },
        "best_of_k_density": (
            {
                str(k): dict(density_summary)
                for k in BEST_OF_K
            }
            if density_summary is not None
            else {}
        ),
        "note": (
            "STRUCT_TO_PROP on this checkpoint is deterministic, so only k=1 is reported. "
            "Density was requested from the model as rho."
        ),
        "predictions_csv": str(OUTPUT_CSV),
    }
    OUTPUT_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
