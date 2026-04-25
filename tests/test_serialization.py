from __future__ import annotations

from importlib import import_module

from conftest import resolve_attr


def _build_task_instance(task_type: str, input_view: dict[str, object], requested_outputs: list[dict[str, object]]) -> object:
    schema = import_module("poly_any2any.schema")
    task_instance_cls = getattr(schema, "TaskInstance")
    metadata = {
        "source_name": "toy_fixture",
        "source_record_id": "fixture-serializer",
        "provenance_type": "curated",
        "source_quality": "high",
    }
    payload = {
        "task_token": f"<TASK:{task_type}>",
        "task_type": task_type,
        "input_view": input_view,
        "requested_outputs": requested_outputs,
        "metadata": metadata,
    }
    return task_instance_cls.model_validate(payload)


def _build_decoding_target(payload: dict[str, object]) -> object:
    schema = import_module("poly_any2any.schema")
    decoding_target_cls = getattr(schema, "DecodingTarget")
    return decoding_target_cls.model_validate(payload)


def test_task_serialization_includes_requested_outputs_only(toy_polymer_example_dict: dict[str, object]) -> None:
    serialize_inputs = resolve_attr(["poly_any2any.serialization"], ["serialize_inputs", "serialize_task_inputs", "format_task_inputs"])
    serialize_targets = resolve_attr(["poly_any2any.serialization"], ["serialize_targets", "serialize_task_outputs", "format_task_outputs"])
    parse_outputs = resolve_attr(["poly_any2any.serialization"], ["parse_model_outputs", "parse_structured_outputs", "deserialize_outputs"])

    task_instance = _build_task_instance(
        "COMPLETE_MISSING",
        input_view={
            "structure": {
                "psmiles": toy_polymer_example_dict["structure"]["psmiles"],
                "architecture_type": toy_polymer_example_dict["structure"]["architecture_type"],
            },
            "properties": [
                {"property_name": "Tg", "value": "MISSING", "units": "C"},
                {"property_name": "dielectric_constant", "value": 3.2, "units": "-"},
            ],
            "process": toy_polymer_example_dict["process"],
            "text": toy_polymer_example_dict["text"],
        },
        requested_outputs=[
            {"kind": "canonical_structure"},
            {"kind": "property", "property_name": "Tg"},
            {"kind": "support", "property_name": "validity"},
            {"kind": "support", "property_name": "uncertainty"},
        ],
    )

    serialized_inputs = serialize_inputs(task_instance)
    target_payload = {
        "canonical_structure": {"pselfies": toy_polymer_example_dict["structure"]["pselfies"]},
        "properties": [{"property_name": "Tg", "value": -20.0, "units": "C"}],
        "validity": True,
        "uncertainty": {"Tg": 1.5},
    }
    serialized_targets = serialize_targets(_build_decoding_target(target_payload))

    assert "<TASK:COMPLETE_MISSING>" in serialized_inputs
    assert "<REQUESTED_OUTPUTS>" in serialized_inputs
    assert "dielectric_constant" in serialized_inputs
    assert "MISSING" in serialized_inputs
    assert "<OUTPUTS>" in serialized_targets
    assert "Tg" in serialized_targets

    parsed = parse_outputs(serialized_targets)
    if hasattr(parsed, "model_dump"):
        parsed_dump = parsed.model_dump(mode="json")
        assert parsed_dump["canonical_structure"]["pselfies"] == toy_polymer_example_dict["structure"]["pselfies"]
        assert parsed_dump["validity"] is True
    else:
        assert parsed["canonical_structure"]["pselfies"] == toy_polymer_example_dict["structure"]["pselfies"]


def test_representation_translation_target_shape(toy_polymer_example_dict_alt: dict[str, object]) -> None:
    serialize_targets = resolve_attr(["poly_any2any.serialization"], ["serialize_targets", "serialize_task_outputs", "format_task_outputs"])

    target_text = serialize_targets(
        _build_decoding_target(
            {
                "source_representation": {"psmiles": toy_polymer_example_dict_alt["structure"]["psmiles"]},
                "target_representation": {"pselfies": toy_polymer_example_dict_alt["structure"]["pselfies"]},
            }
        )
    )

    assert "<OUTPUTS>" in target_text
    assert "source_representation" in target_text or "target_representation" in target_text
