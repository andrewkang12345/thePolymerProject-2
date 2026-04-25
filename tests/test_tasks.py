from __future__ import annotations

from importlib import import_module

from conftest import invoke_with_supported_kwargs, resolve_attr


def test_task_masking_creates_selective_output_request(toy_polymer_example_dict_third: dict[str, object]) -> None:
    masking_module = import_module("poly_any2any.tasks.masking")
    schema = import_module("poly_any2any.schema")

    build_task = resolve_attr(
        ["poly_any2any.tasks", "poly_any2any.tasks.masking"],
        ["build_task_instance", "sample_task_instance", "make_task_instance", "build_task", "create_task_instance"],
    )

    mask_config_cls = getattr(masking_module, "MaskingConfig", None)
    mask_config = mask_config_cls(modality_dropout=0.0, property_dropout=1.0, structure_dropout=0.0) if mask_config_cls else None

    polymer_example_cls = getattr(schema, "PolymerExample")
    example = polymer_example_cls.model_validate(toy_polymer_example_dict_third)
    task_instance = invoke_with_supported_kwargs(
        build_task,
        example=example,
        polymer_example=example,
        task_type="PARTIAL_TO_STRUCT",
        masking_config=mask_config,
    )

    task_type = getattr(task_instance, "task_type", None) or task_instance["task_type"]
    requested_outputs = getattr(task_instance, "requested_outputs", None) or task_instance["requested_outputs"]
    input_view = getattr(task_instance, "input_view", None) or task_instance["input_view"]

    assert task_type == "PARTIAL_TO_STRUCT"
    assert any((getattr(item, "kind", None) or item.get("kind")) in {"canonical_structure", "structure"} for item in requested_outputs)
    assert "properties" in input_view
    assert any((getattr(prop, "value", None) if hasattr(prop, "value") else prop.get("value")) in {"MISSING", None} for prop in input_view["properties"])


def test_structure_to_property_task_keeps_visible_structure_out_of_targets(toy_polymer_example_dict: dict[str, object]) -> None:
    schema = import_module("poly_any2any.schema")
    build_task = resolve_attr(
        ["poly_any2any.tasks", "poly_any2any.tasks.masking"],
        ["build_task_instance", "sample_task_instance", "make_task_instance", "build_task", "create_task_instance"],
    )

    polymer_example_cls = getattr(schema, "PolymerExample")
    example = polymer_example_cls.model_validate(toy_polymer_example_dict)
    task_instance = invoke_with_supported_kwargs(
        build_task,
        example=example,
        polymer_example=example,
        task_type="STRUCT_TO_PROP",
    )

    requested_outputs = getattr(task_instance, "requested_outputs", None) or task_instance["requested_outputs"]
    serialized_target_names = {
        (getattr(item, "property_name", None) or item.get("property_name") or item.get("kind"))
        for item in requested_outputs
    }

    assert "Tg" in serialized_target_names or "property" in serialized_target_names
    assert "canonical_structure" not in serialized_target_names
