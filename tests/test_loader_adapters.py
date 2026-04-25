from __future__ import annotations

from pathlib import Path

import pytest

from poly_any2any.data.loaders import (
    BigSMILESConversionLoader,
    HTPMDLoader,
    KhazanaLoader,
    OMGLoader,
    OpenPolyLoader,
    PI1MLoader,
    PolyOneLoader,
    PolyMetriXLoader,
    ToPoRgLoader,
)


LOADERS = [
    (OMGLoader, "omg.jsonl"),
    (KhazanaLoader, "khazana.jsonl"),
    (OpenPolyLoader, "openpoly.jsonl"),
    (PolyMetriXLoader, "polymetrix.jsonl"),
    (HTPMDLoader, "htp_md.jsonl"),
    (PI1MLoader, "pi1m.jsonl"),
    (PolyOneLoader, "polyone.jsonl"),
    (BigSMILESConversionLoader, "bigsmiles_conversion.jsonl"),
    (ToPoRgLoader, "toporg.jsonl"),
]


@pytest.mark.parametrize("loader_cls,fixture_name", LOADERS)
def test_fixture_backed_loader_normalizes_examples(loader_cls, fixture_name):
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "datasets"
    loader = loader_cls(fixture_dir=fixture_dir)
    examples = loader.load_examples()
    assert len(examples) == 2
    assert all(example.source_name == loader.dataset_name for example in examples)
    assert all(example.provenance is not None for example in examples)
    assert all(example.provenance.source_record_id for example in examples)
    assert loader.fixture_path().name == fixture_name


def test_polyone_loader_preserves_all_public_property_columns():
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "datasets"
    loader = PolyOneLoader(fixture_dir=fixture_dir)
    example = loader.load_examples()[0]
    assert len(example.properties) == 37
    assert set(example.property_names()) == set(PolyOneLoader.PROPERTY_UNITS)
