from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from poly_any2any.data.normalization.models import (
    CanonicalStructureType,
    DecodingTarget,
    InputView,
    OutputRequest,
    PolymerExample,
    PropertySlot,
    TaskInstance,
    TaskType,
)


@dataclass
class MaskingConfig:
    modality_dropout: float = 0.15
    property_dropout: float = 0.25
    structure_dropout: float = 0.20
    process_dropout: float = 0.10
    text_dropout: float = 0.10


def _rng(rng: random.Random | None = None) -> random.Random:
    return rng if rng is not None else random.Random(0)


def _normalize_task_type(task_type: TaskType | str | None, example: PolymerExample) -> str:
    if task_type is None:
        if example.task_candidates:
            candidate = example.task_candidates[0]
            return candidate.value if hasattr(candidate, "value") else str(candidate)
        return TaskType.COMPLETE_MISSING.value
    return task_type.value if hasattr(task_type, "value") else str(task_type)


def _masked_properties(example: PolymerExample, masking_config: MaskingConfig, rng: random.Random) -> list[PropertySlot]:
    masked: list[PropertySlot] = []
    for slot in example.properties:
        payload = slot.model_dump(mode="json")
        if rng.random() < masking_config.property_dropout:
            if slot.property_type.value == "categorical":
                payload["categorical_value"] = "MISSING"
                payload["value"] = "MISSING"
            else:
                payload["value"] = "MISSING"
        masked.append(PropertySlot.model_validate(payload))
    return masked


def _masked_structure(example: PolymerExample, masking_config: MaskingConfig, rng: random.Random) -> dict[str, Any]:
    structure = example.structure.model_dump(mode="json")
    if structure.get("psmiles") and rng.random() < masking_config.structure_dropout:
        structure["psmiles"] = None
    if structure.get("pselfies") and rng.random() < masking_config.structure_dropout:
        structure["pselfies"] = None
    return structure


def _choose_structure_request(canonical_target: str) -> OutputRequest:
    return OutputRequest(kind="canonical_structure", representation=canonical_target)


def _property_requests(example: PolymerExample) -> list[OutputRequest]:
    return [OutputRequest(kind="property", property_name=slot.property_name, units=slot.units) for slot in example.properties]


def build_task_instance(
    example: PolymerExample,
    *,
    task_type: TaskType | str | None = None,
    masking_config: MaskingConfig | None = None,
    canonical_target: str = CanonicalStructureType.pselfies.value,
    rng: random.Random | None = None,
) -> TaskInstance:
    masking_config = masking_config or MaskingConfig()
    rng = _rng(rng)
    task_name = _normalize_task_type(task_type, example)

    input_view = InputView(
        structure=_masked_structure(example, masking_config, rng),
        properties=_masked_properties(example, masking_config, rng),
        process=example.process.model_dump(mode="json"),
        text=example.text.model_dump(mode="json"),
        optional_modalities=example.optional_modalities.model_dump(mode="json"),
        available_modalities=["structure", "properties", "process", "text"],
    )

    requested_outputs: list[OutputRequest] = []
    decoding_target = DecodingTarget()

    if task_name == TaskType.STRUCT_TO_PROP.value:
        requested_outputs = _property_requests(example)
        decoding_target.properties = example.properties
        input_view.properties = []
    elif task_name == TaskType.PROP_TO_STRUCT.value:
        requested_outputs = [_choose_structure_request(canonical_target)]
        decoding_target.canonical_structure = {canonical_target: getattr(example.structure, canonical_target)}
        input_view.structure = {}
    elif task_name == TaskType.PARTIAL_TO_STRUCT.value:
        requested_outputs = [_choose_structure_request(canonical_target)]
        decoding_target.canonical_structure = {canonical_target: getattr(example.structure, canonical_target)}
    elif task_name == TaskType.REP_TRANSLATE.value:
        source_repr = "psmiles" if example.structure.psmiles else "pselfies"
        target_repr = "pselfies" if source_repr == "psmiles" else "psmiles"
        input_view.structure = {source_repr: getattr(example.structure, source_repr)}
        requested_outputs = [OutputRequest(kind="structure", representation=target_repr, property_name=target_repr)]
        decoding_target.source_representation = {source_repr: getattr(example.structure, source_repr)}
        decoding_target.target_representation = {target_repr: getattr(example.structure, target_repr)}
    elif task_name == TaskType.PROCESS_TO_PROP.value:
        requested_outputs = _property_requests(example)
        decoding_target.properties = example.properties
    elif task_name == TaskType.CONSTRAINED_DESIGN.value:
        requested_outputs = [
            _choose_structure_request(canonical_target),
            OutputRequest(kind="support", property_name="validity"),
        ]
        decoding_target.canonical_structure = {canonical_target: getattr(example.structure, canonical_target)}
        decoding_target.validity = True
        input_view.structure = {}
    else:
        missing_property_requests = []
        target_properties = []
        for visible, original in zip(input_view.properties, example.properties, strict=False):
            visible_value = visible.categorical_value if visible.property_type.value == "categorical" else visible.value
            if visible_value in {None, "MISSING"}:
                missing_property_requests.append(OutputRequest(kind="property", property_name=original.property_name, units=original.units))
                target_properties.append(original)
        requested_outputs = missing_property_requests or _property_requests(example)
        decoding_target.properties = target_properties or example.properties
        if not input_view.structure.get(canonical_target):
            requested_outputs.insert(0, _choose_structure_request(canonical_target))
            decoding_target.canonical_structure = {canonical_target: getattr(example.structure, canonical_target)}
        decoding_target.validity = True
        if example.properties:
            uncertainty = {
                slot.property_name: slot.uncertainty
                for slot in example.properties
                if slot.uncertainty is not None
            }
            if uncertainty:
                decoding_target.uncertainty = uncertainty

    return TaskInstance(
        example_id=example.example_id,
        task_type=task_name,
        task_token=f"<TASK:{task_name}>",
        input_view=input_view,
        requested_outputs=requested_outputs,
        decoding_target=decoding_target,
        canonical_target_type=canonical_target,
        metadata={
            "source_name": example.source_name,
            "source_record_id": example.source_record_id,
            "provenance_type": example.provenance_type.value if hasattr(example.provenance_type, "value") else str(example.provenance_type),
            "source_quality": example.source_quality.value if hasattr(example.source_quality, "value") else str(example.source_quality),
        },
    )
