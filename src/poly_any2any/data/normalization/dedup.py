"""Deduplication helpers for normalized polymer records."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from poly_any2any.data.normalization.models import PolymerExample


_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return _NON_ALNUM.sub(" ", value.lower()).strip()


def _canonical_key(example: PolymerExample) -> tuple[str, ...]:
    structure = example.canonical_structure() or ""
    name = _normalize_text(example.text.polymer_name)
    return (structure.strip().lower(), name)


@dataclass(frozen=True)
class DeduplicationResult:
    unique_examples: list[PolymerExample]
    duplicate_groups: list[list[str]]


def deduplicate_examples(
    examples: list[PolymerExample],
    *,
    key_fn: Callable[[PolymerExample], tuple[str, ...]] | None = None,
) -> DeduplicationResult:
    """Collapse exact or near-exact polymer duplicates while preserving first occurrence."""

    key_fn = key_fn or _canonical_key
    seen: dict[tuple[str, ...], PolymerExample] = {}
    duplicate_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    unique_examples: list[PolymerExample] = []

    for example in examples:
        key = key_fn(example)
        if key not in seen:
            seen[key] = example
            unique_examples.append(example)
            duplicate_groups[key].append(example.example_id)
            continue
        duplicate_groups[key].append(example.example_id)

    return DeduplicationResult(
        unique_examples=unique_examples,
        duplicate_groups=[group for group in duplicate_groups.values() if len(group) > 1],
    )
