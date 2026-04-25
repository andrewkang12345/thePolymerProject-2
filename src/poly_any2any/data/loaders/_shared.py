"""Shared helper functions for dataset adapters."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.normalization.models import ArchitectureType, PropertySlot


def normalize_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def architecture_from_text(value: str | None) -> ArchitectureType:
    if not value:
        return ArchitectureType.unknown
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    for item in ArchitectureType:
        if item.value == normalized:
            return item
    return ArchitectureType.unknown


def build_properties(items: list[dict[str, Any]]) -> list[PropertySlot]:
    return [PropertySlot(**item) for item in items]
