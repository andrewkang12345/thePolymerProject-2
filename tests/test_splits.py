from __future__ import annotations

from poly_any2any.data.normalization.models import PolymerExample
from poly_any2any.data.splits import random_split, source_aware_split, structure_group_split, time_aware_split


def _example(example_id: str, source: str, year: int, structure: str) -> PolymerExample:
    return PolymerExample(
        example_id=example_id,
        source_name=source,
        source_record_id=example_id,
        provenance={"source_name": source, "source_record_id": example_id, "publication_year": year},
        text={"polymer_name": example_id},
        structure={"pselfies": structure, "psmiles": structure},
    )


def test_random_split_respects_requested_sizes():
    examples = [_example(f"ex-{i}", "S", 2020 + i, f"[STAR]C{i}[STAR]") for i in range(10)]
    result = random_split(examples, seed=3, val_fraction=0.2, test_fraction=0.2)
    assert len(result.train) + len(result.val) + len(result.test) == 10


def test_source_aware_split_keeps_sources_together():
    examples = [
        _example("a1", "A", 2020, "[STAR]AA[STAR]"),
        _example("a2", "A", 2021, "[STAR]AB[STAR]"),
        _example("b1", "B", 2022, "[STAR]BA[STAR]"),
        _example("c1", "C", 2023, "[STAR]CA[STAR]"),
    ]
    result = source_aware_split(examples, seed=1, val_fraction=0.25, test_fraction=0.25)
    split_membership = {}
    for split_name, split_examples in {"train": result.train, "val": result.val, "test": result.test}.items():
        for example in split_examples:
            split_membership.setdefault(example.source_name, split_name)
            assert split_membership[example.source_name] == split_name


def test_structure_group_split_keeps_duplicate_structures_together():
    examples = [
        _example("a1", "A", 2020, "[STAR]CCO[STAR]"),
        _example("a2", "B", 2021, "[STAR]CCO[STAR]"),
        _example("b1", "C", 2022, "[STAR]NCCN[STAR]"),
        _example("c1", "D", 2023, "[STAR]OCCO[STAR]"),
    ]
    result = structure_group_split(examples, seed=7, val_fraction=0.25, test_fraction=0.25)
    membership = {}
    for split_name, split_examples in {"train": result.train, "val": result.val, "test": result.test}.items():
        for example in split_examples:
            membership.setdefault(example.canonical_structure(), split_name)
            assert membership[example.canonical_structure()] == split_name


def test_time_aware_split_orders_by_year():
    examples = [
        _example("a1", "A", 2018, "[STAR]CCO[STAR]"),
        _example("a2", "A", 2019, "[STAR]CCO[STAR]"),
        _example("b1", "B", 2020, "[STAR]NCCN[STAR]"),
        _example("c1", "C", 2021, "[STAR]OCCO[STAR]"),
    ]
    result = time_aware_split(examples, val_fraction=0.25, test_fraction=0.25)
    assert all(example.provenance.publication_year <= 2019 for example in result.train)
    assert any(example.provenance.publication_year == 2020 for example in result.val + result.test)

