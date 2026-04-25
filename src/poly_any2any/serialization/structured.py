from __future__ import annotations

from html import escape
from typing import Any
from xml.etree import ElementTree as ET

from pydantic import BaseModel, Field

from poly_any2any.data.normalization.models import DecodingTarget, OutputRequest, PropertySlot, TaskInstance

STRUCTURE_TAGS = {
    "pselfies": "STRUCT_PSELFIES",
    "psmiles": "STRUCT_PSMILES",
    "bigsmiles": "STRUCT_BIGSMILES",
}


class ParsedOutputs(BaseModel):
    canonical_structure: dict[str, Any] = Field(default_factory=dict)
    properties: list[dict[str, Any]] = Field(default_factory=list)
    validity: bool | None = None
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    source_representation: dict[str, Any] = Field(default_factory=dict)
    target_representation: dict[str, Any] = Field(default_factory=dict)
    support: dict[str, Any] = Field(default_factory=dict)


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return escape(str(value))


def _attrs(attributes: dict[str, Any]) -> str:
    parts = [f'{key}="{escape(str(value))}"' for key, value in attributes.items() if value is not None]
    return f" {' '.join(parts)}" if parts else ""


def _serialize_property(slot: PropertySlot | dict[str, Any], *, allow_missing: bool = True) -> str:
    payload = slot.model_dump(mode="json") if isinstance(slot, PropertySlot) else dict(slot)
    attributes: dict[str, Any] = {"name": payload.get("property_name")}
    if payload.get("units") is not None:
        attributes["units"] = payload["units"]
    conditions = payload.get("conditions") or {}
    for key, value in conditions.items():
        attributes[key] = value
    value = payload.get("categorical_value")
    if value is None:
        value = payload.get("value")
    if value is None and allow_missing:
        value = "MISSING"
    return f"<PROP{_attrs(attributes)}>{_to_text(value)}</PROP>"


def _serialize_structure_fields(structure: dict[str, Any]) -> list[str]:
    fragments: list[str] = []
    for key, value in structure.items():
        if value is None or value == [] or value == {}:
            continue
        if key in STRUCTURE_TAGS:
            fragments.append(f"<{STRUCTURE_TAGS[key]}>{_to_text(value)}</{STRUCTURE_TAGS[key]}>")
            continue
        tag = key.upper()
        fragments.append(f"<{tag}>{_to_text(value)}</{tag}>")
    return fragments


def _serialize_request(request: OutputRequest | dict[str, Any]) -> str:
    item = request if isinstance(request, OutputRequest) else OutputRequest.model_validate(request)
    if item.kind == "canonical_structure":
        representation = item.representation or "pselfies"
        return f'<CANONICAL_STRUCTURE representation="{representation}"/>'
    if item.kind == "property":
        attrs = {"name": item.property_name or item.name}
        if item.units:
            attrs["units"] = item.units
        return f"<PROP{_attrs(attrs)}/>"
    tag = (item.property_name or item.name or item.kind).upper()
    return f"<{tag}/>"


def serialize_inputs(task_instance: TaskInstance) -> str:
    task_value = task_instance.task_type.value if hasattr(task_instance.task_type, "value") else task_instance.task_type
    parts = [f"<TASK:{task_value}>", "<INPUTS>"]
    parts.extend(_serialize_structure_fields(task_instance.input_view.structure))
    parts.extend(_serialize_property(slot) for slot in task_instance.input_view.properties)
    for field_name, value in task_instance.input_view.process.items():
        if value is not None:
            tag = field_name.upper()
            parts.append(f"<{tag}>{_to_text(value)}</{tag}>")
    for field_name, value in task_instance.input_view.text.items():
        if value is None:
            continue
        tag = field_name.upper()
        if isinstance(value, list):
            parts.append(f"<{tag}>{_to_text(', '.join(str(item) for item in value))}</{tag}>")
        else:
            parts.append(f"<{tag}>{_to_text(value)}</{tag}>")
    parts.append("</INPUTS>")
    parts.append("<REQUESTED_OUTPUTS>")
    parts.extend(_serialize_request(request) for request in task_instance.requested_outputs)
    parts.append("</REQUESTED_OUTPUTS>")
    return "\n".join(parts)


def serialize_targets(decoding_target: DecodingTarget) -> str:
    parts = ["<OUTPUTS>"]
    if decoding_target.canonical_structure:
        parts.extend(_serialize_structure_fields(decoding_target.canonical_structure))
    for property_slot in decoding_target.properties:
        parts.append(_serialize_property(property_slot, allow_missing=False))
    if decoding_target.validity is not None:
        parts.append(f"<VALIDITY>{_to_text(decoding_target.validity)}</VALIDITY>")
    if decoding_target.uncertainty:
        for key, value in decoding_target.uncertainty.items():
            parts.append(f'<UNCERTAINTY name="{escape(str(key))}">{_to_text(value)}</UNCERTAINTY>')
    if decoding_target.source_representation:
        for key, value in decoding_target.source_representation.items():
            parts.append(f'<source_representation type="{escape(str(key))}">{_to_text(value)}</source_representation>')
    if decoding_target.target_representation:
        for key, value in decoding_target.target_representation.items():
            parts.append(f'<target_representation type="{escape(str(key))}">{_to_text(value)}</target_representation>')
    for key, value in decoding_target.support.items():
        tag = key.upper()
        parts.append(f"<{tag}>{_to_text(value)}</{tag}>")
    parts.append("</OUTPUTS>")
    return "\n".join(parts)


def parse_model_outputs(text: str) -> ParsedOutputs:
    root = ET.fromstring(text)
    parsed = ParsedOutputs()
    for child in root:
        tag = child.tag.upper()
        child_text = (child.text or "").strip()
        if tag.startswith("STRUCT_"):
            repr_name = tag.replace("STRUCT_", "").lower()
            parsed.canonical_structure[repr_name] = child_text
        elif tag == "PROP":
            parsed.properties.append(
                {
                    "property_name": child.attrib.get("name"),
                    "value": child_text,
                    "units": child.attrib.get("units"),
                }
            )
        elif tag == "VALIDITY":
            parsed.validity = child_text.lower() == "true"
        elif tag == "UNCERTAINTY":
            parsed.uncertainty[child.attrib.get("name", "unknown")] = child_text
        elif tag == "SOURCE_REPRESENTATION":
            parsed.source_representation[child.attrib.get("type", "unknown")] = child_text
        elif tag == "TARGET_REPRESENTATION":
            parsed.target_representation[child.attrib.get("type", "unknown")] = child_text
        else:
            parsed.support[tag.lower()] = child_text
    return parsed
