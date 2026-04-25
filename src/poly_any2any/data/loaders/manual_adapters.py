"""Adapter-only loaders for sources that require manual ingestion or compliance review."""

from __future__ import annotations

from pathlib import Path

from poly_any2any.data.normalization.models import PolymerExample


class ManualAdapterOnlyLoader:
    dataset_name = "manual_adapter"
    ingestion_instructions = "Manual ingestion required. See dataset card and compliance notes."

    def __init__(self, fixture_dir: str | Path | None = None) -> None:
        del fixture_dir

    def load_examples(self, raw_dir: str | Path | None = None) -> list[PolymerExample]:
        del raw_dir
        return []


class PoLyInfoAdapter(ManualAdapterOnlyLoader):
    dataset_name = "polyinfo"


class PolyVERSEAdapter(ManualAdapterOnlyLoader):
    dataset_name = "polyverse"


class PolyOneAdapter(ManualAdapterOnlyLoader):
    dataset_name = "polyone"


class RadonPyAdapter(ManualAdapterOnlyLoader):
    dataset_name = "radonpy"


class PolymerGasSeparationMembraneDBAdapter(ManualAdapterOnlyLoader):
    dataset_name = "polymer_gas_separation_membrane_db"


class PubChemAdapter(ManualAdapterOnlyLoader):
    dataset_name = "pubchem"


class USPTOBulkAdapter(ManualAdapterOnlyLoader):
    dataset_name = "uspto_bulk"


class USPTOLLMAdapter(ManualAdapterOnlyLoader):
    dataset_name = "uspto_llm"


class OpenAlexAdapter(ManualAdapterOnlyLoader):
    dataset_name = "openalex"
