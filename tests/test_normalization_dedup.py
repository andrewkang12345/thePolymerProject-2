from __future__ import annotations

from poly_any2any.data.normalization.dedup import deduplicate_examples
from poly_any2any.data.normalization.models import PolymerExample


def test_deduplicate_examples_groups_canonical_matches():
    base = PolymerExample(
        example_id="ex-1",
        source_name="A",
        source_record_id="1",
        text={"polymer_name": "Polymer A"},
        structure={"pselfies": "[STAR]CCO[STAR]", "psmiles": "*CCO*"},
    )
    duplicate = PolymerExample(
        example_id="ex-2",
        source_name="B",
        source_record_id="2",
        text={"polymer_name": "Polymer A"},
        structure={"pselfies": "[STAR]CCO[STAR]", "psmiles": "*CCO*"},
    )
    unique = PolymerExample(
        example_id="ex-3",
        source_name="C",
        source_record_id="3",
        text={"polymer_name": "Polymer B"},
        structure={"pselfies": "[STAR]NCCN[STAR]", "psmiles": "*NCCN*"},
    )

    result = deduplicate_examples([base, duplicate, unique])

    assert [example.example_id for example in result.unique_examples] == ["ex-1", "ex-3"]
    assert result.duplicate_groups == [["ex-1", "ex-2"]]

