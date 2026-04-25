"""Data utilities for poly_any2any."""

from poly_any2any.data.normalization.models import (
    ArchitectureType,
    CanonicalStructureType,
    DecodingTarget,
    InputView,
    OptionalModalities,
    OutputRequest,
    PolymerExample,
    ProcessFields,
    PropertySlot,
    PropertyType,
    ProvenanceType,
    RetrievalMetadata,
    SourceProvenance,
    SourceQuality,
    StructureFields,
    TaskInstance,
    TaskType,
    TextFields,
)

__all__ = [
    "ArchitectureType",
    "CanonicalStructureType",
    "DecodingTarget",
    "InputView",
    "OptionalModalities",
    "OutputRequest",
    "PolymerExample",
    "ProcessFields",
    "PropertySlot",
    "PropertyType",
    "ProvenanceType",
    "PolyAny2AnyCollator",
    "RetrievalMetadata",
    "SourceProvenance",
    "SourceQuality",
    "StructureFields",
    "TaskInstance",
    "TaskType",
    "TextFields",
    "build_collator",
]


def __getattr__(name: str):
    if name in {"PolyAny2AnyCollator", "build_collator"}:
        from poly_any2any.data.collator import PolyAny2AnyCollator, build_collator

        mapping = {
            "PolyAny2AnyCollator": PolyAny2AnyCollator,
            "build_collator": build_collator,
        }
        return mapping[name]
    raise AttributeError(name)
