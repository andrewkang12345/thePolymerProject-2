#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.data.normalization.models import PolymerExample, PropertySlot, PropertyType
from poly_any2any.models.model import PolyAny2AnyModel
from poly_any2any.models.tokenization import build_tokenizer
from poly_any2any.serialization.structured import parse_model_outputs
from poly_any2any.tasks import MaskingConfig, build_task_instance


WEB_DIR = ROOT / "webapp"
STATIC_DIR = WEB_DIR / "static"
DEFAULT_CHECKPOINT = (
    ROOT
    / "outputs"
    / "train"
    / "polyany2any_polyone1m_path_a_from_p1m_ddp_4gpu_b192"
    / "best.pt"
)

SPECIAL_TOKENS = [
    "<TASK:COMPLETE_MISSING>",
    "<TASK:STRUCT_TO_PROP>",
    "<TASK:PROP_TO_STRUCT>",
    "<TASK:PARTIAL_TO_STRUCT>",
    "<TASK:REP_TRANSLATE>",
    "<TASK:PROCESS_TO_PROP>",
    "<TASK:CONSTRAINED_DESIGN>",
    "<INPUTS>",
    "<REQUESTED_OUTPUTS>",
    "<OUTPUTS>",
    "<STRUCT_PSELFIES>",
    "<STRUCT_PSMILES>",
    "<STRUCT_BIGSMILES>",
]


class PropertyInput(BaseModel):
    name: str
    value: float | str | None = None
    units: str | None = None


class PredictRequest(BaseModel):
    task_type: Literal["STRUCT_TO_PROP", "PROP_TO_STRUCT", "REP_TRANSLATE"]
    psmiles: str | None = None
    pselfies: str | None = None
    target_representation: Literal["psmiles", "pselfies"] | None = None
    requested_properties: list[str] = Field(default_factory=list)
    properties: list[PropertyInput] = Field(default_factory=list)


class PredictResponse(BaseModel):
    task_type: str
    raw_output: str
    parsed_output: dict[str, Any]
    property_predictions: list[dict[str, Any]] = Field(default_factory=list)
    checkpoint: str
    device: str


def _inverse_scaled_numeric(value: str | float | None) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    sign = -1.0 if numeric < 0 else 1.0
    return sign * math.expm1(abs(numeric))


def _property_slots_for_request(request: PredictRequest) -> list[PropertySlot]:
    if request.task_type == "STRUCT_TO_PROP":
        names = request.requested_properties or ["Tg", "YM", "rho", "Egc"]
        return [
            PropertySlot(
                property_name=name.strip(),
                property_type=PropertyType.continuous,
                value=0.0,
                units=None,
            )
            for name in names
            if name.strip()
        ]
    slots: list[PropertySlot] = []
    for item in request.properties:
        if not item.name.strip():
            continue
        value: float | str | None = item.value
        property_type = PropertyType.continuous
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                property_type = PropertyType.categorical
        slots.append(
            PropertySlot(
                property_name=item.name.strip(),
                property_type=property_type,
                value=value if property_type == PropertyType.continuous else None,
                categorical_value=str(value) if property_type == PropertyType.categorical and value is not None else None,
                units=item.units,
            )
        )
    return slots


def _source_representation(request: PredictRequest) -> str | None:
    if request.psmiles:
        return "psmiles"
    if request.pselfies:
        return "pselfies"
    return None


def _build_example(request: PredictRequest) -> PolymerExample:
    return PolymerExample(
        example_id="webapp-input",
        source_name="webapp",
        source_record_id="webapp-input",
        structure={
            "psmiles": request.psmiles or None,
            "pselfies": request.pselfies or None,
        },
        properties=_property_slots_for_request(request),
        task_candidates=[request.task_type],
    )


class ModelService:
    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tokenizer = build_tokenizer(special_tokens=SPECIAL_TOKENS)
        self.model = PolyAny2AnyModel(
            tokenizer=self.tokenizer,
            family="p1m_path_a",
            backbone_name="dual_correctdeepchem_pselfies_shared",
            scratch_variant="deep",
            pretrained_checkpoint=None,
            structure_max_length=192,
            translation_max_length=160,
            max_new_tokens=96,
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()

    def _task_for_request(self, request: PredictRequest):
        example = _build_example(request)
        masking = MaskingConfig(
            modality_dropout=0.0,
            property_dropout=0.0,
            structure_dropout=0.0,
            process_dropout=0.0,
            text_dropout=0.0,
        )
        task = build_task_instance(
            example,
            task_type=request.task_type,
            masking_config=masking,
            canonical_target="pselfies",
        )
        if request.task_type == "REP_TRANSLATE":
            source = _source_representation(request)
            if source is None:
                raise HTTPException(status_code=400, detail="Provide pSMILES or pSELFIES for REP_TRANSLATE.")
            target = request.target_representation or ("pselfies" if source == "psmiles" else "psmiles")
            if target == source:
                raise HTTPException(status_code=400, detail="Target representation must differ from the source.")
            task.input_view.structure = {source: request.psmiles if source == "psmiles" else request.pselfies}
            task.decoding_target.target_representation = {target: "C" if target == "psmiles" else "[C]"}
        if request.task_type == "STRUCT_TO_PROP" and not _source_representation(request):
            raise HTTPException(status_code=400, detail="Provide pSMILES or pSELFIES for STRUCT_TO_PROP.")
        if request.task_type == "PROP_TO_STRUCT" and not request.properties:
            raise HTTPException(status_code=400, detail="Provide at least one property for PROP_TO_STRUCT.")
        return task

    def predict(self, request: PredictRequest) -> PredictResponse:
        task = self._task_for_request(request)
        assert self.model.path_a is not None
        with torch.inference_mode():
            raw_output = self.model.path_a.generate_texts([task])[0]
        try:
            parsed = parse_model_outputs(raw_output).model_dump(mode="json")
        except Exception:
            parsed = {"parse_error": True}
        property_predictions = []
        for item in parsed.get("properties", []):
            scaled = item.get("value")
            property_predictions.append(
                {
                    "property_name": item.get("property_name"),
                    "scaled_value": scaled,
                    "value": _inverse_scaled_numeric(scaled),
                    "units": item.get("units"),
                }
            )
        return PredictResponse(
            task_type=request.task_type,
            raw_output=raw_output,
            parsed_output=parsed,
            property_predictions=property_predictions,
            checkpoint=str(self.checkpoint_path),
            device=str(self.device),
        )


def create_app(checkpoint_path: Path = DEFAULT_CHECKPOINT) -> FastAPI:
    app = FastAPI(title="Poly Any-to-Any")
    service: ModelService | None = None

    @app.on_event("startup")
    def load_model() -> None:
        nonlocal service
        service = ModelService(checkpoint_path)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": service is not None,
            "checkpoint": str(checkpoint_path),
            "device": str(service.device) if service is not None else None,
        }

    @app.post("/api/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        if service is None:
            raise HTTPException(status_code=503, detail="Model is still loading.")
        return service.predict(request)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app(Path(os.environ.get("POLY_ANY2ANY_CHECKPOINT", DEFAULT_CHECKPOINT)))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, reload=False)
