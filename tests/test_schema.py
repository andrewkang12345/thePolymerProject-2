from __future__ import annotations

from importlib import import_module


def test_polymer_example_roundtrip_preserves_sparse_fields(toy_polymer_example_dict: dict[str, object]) -> None:
    schema = import_module("poly_any2any.schema")
    polymer_example_cls = getattr(schema, "PolymerExample")

    example = polymer_example_cls.model_validate(toy_polymer_example_dict)
    dumped = example.model_dump(mode="json")
    restored = polymer_example_cls.model_validate(dumped)

    assert restored.model_dump(mode="json") == dumped
    assert restored.structure.pselfies == toy_polymer_example_dict["structure"]["pselfies"]
    assert restored.properties[0].property_name == "Tg"
    assert restored.task_candidates


def test_schema_exports_core_task_types() -> None:
    schema = import_module("poly_any2any.schema")
    for attr in [
        "TaskInstance",
        "InputView",
        "OutputRequest",
        "DecodingTarget",
        "RetrievalMetadata",
        "ProvenanceType",
        "SourceQuality",
        "TaskType",
    ]:
        assert hasattr(schema, attr), f"Missing schema export: {attr}"

