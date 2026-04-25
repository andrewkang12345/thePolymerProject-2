"""Deterministic split utilities for polymer examples."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

from poly_any2any.data.normalization.models import PolymerExample


@dataclass(frozen=True)
class SplitResult:
    train: list[PolymerExample]
    val: list[PolymerExample]
    test: list[PolymerExample]


def _partition(items: list[PolymerExample], val_fraction: float, test_fraction: float) -> SplitResult:
    total = len(items)
    test_size = max(1 if total >= 3 else 0, int(round(total * test_fraction)))
    val_size = max(1 if total >= 3 else 0, int(round(total * val_fraction)))
    if test_size + val_size >= total and total >= 3:
        overflow = test_size + val_size - (total - 1)
        if overflow > 0:
            val_size = max(1 if total >= 3 else 0, val_size - overflow)
    train_size = max(0, total - val_size - test_size)
    return SplitResult(
        train=items[:train_size],
        val=items[train_size : train_size + val_size],
        test=items[train_size + val_size :],
    )


def _partition_groups(
    groups: list[list[PolymerExample]],
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int = 0,
) -> SplitResult:
    rng = random.Random(seed)
    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)
    total = sum(len(group) for group in shuffled_groups)
    target_test = total * test_fraction
    target_val = total * val_fraction
    train: list[PolymerExample] = []
    val: list[PolymerExample] = []
    test: list[PolymerExample] = []
    train_count = val_count = test_count = 0

    for group in shuffled_groups:
        group_size = len(group)
        projected_test = abs((test_count + group_size) - target_test)
        projected_val = abs((val_count + group_size) - target_val)
        projected_train = abs((train_count + group_size) - (total - target_test - target_val))
        scores = {
            "test": projected_test,
            "val": projected_val,
            "train": projected_train,
        }
        split_name = min(scores, key=scores.get)
        if split_name == "test":
            test.extend(group)
            test_count += group_size
        elif split_name == "val":
            val.extend(group)
            val_count += group_size
        else:
            train.extend(group)
            train_count += group_size

    return SplitResult(train=train, val=val, test=test)


def random_split(
    examples: list[PolymerExample],
    *,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> SplitResult:
    rng = random.Random(seed)
    items = list(examples)
    rng.shuffle(items)
    return _partition(items, val_fraction, test_fraction)


def source_aware_split(
    examples: list[PolymerExample],
    *,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> SplitResult:
    groups: dict[str, list[PolymerExample]] = defaultdict(list)
    for example in examples:
        groups[example.source_name].append(example)
    grouped_items = list(groups.values())
    return _partition_groups(grouped_items, val_fraction=val_fraction, test_fraction=test_fraction, seed=seed)


def structure_group_split(
    examples: list[PolymerExample],
    *,
    group_fn: Callable[[PolymerExample], str] | None = None,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> SplitResult:
    group_fn = group_fn or (lambda ex: ex.canonical_structure() or ex.text.polymer_name or ex.example_id)
    groups: dict[str, list[PolymerExample]] = defaultdict(list)
    for example in examples:
        groups[group_fn(example)].append(example)
    grouped_items = list(groups.values())
    return _partition_groups(grouped_items, val_fraction=val_fraction, test_fraction=test_fraction, seed=seed)


def time_aware_split(
    examples: list[PolymerExample],
    *,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> SplitResult:
    ordered_items = sorted(
        examples,
        key=lambda ex: (
            ex.provenance.publication_year if ex.provenance and ex.provenance.publication_year else 0,
            ex.source_name,
            ex.example_id,
        ),
    )
    return _partition(ordered_items, val_fraction, test_fraction)
