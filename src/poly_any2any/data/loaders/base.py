"""Base classes for fixture-backed dataset loaders."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterable

from poly_any2any.data.normalization.models import (
    ArchitectureType,
    CanonicalStructureType,
    PolymerExample,
    ProvenanceType,
    PropertySlot,
    PropertyType,
    SourceProvenance,
    SourceQuality,
    TaskType,
)


class FixtureBackedDatasetLoader(ABC):
    """Base class for dataset adapters that can be backed by local fixture files."""

    dataset_name: str = ""
    fixture_filename: str = ""
    canonical_structure_type: CanonicalStructureType = CanonicalStructureType.pselfies

    def __init__(self, fixture_dir: str | Path | None = None) -> None:
        self.fixture_dir = Path(fixture_dir) if fixture_dir is not None else None

    def fixture_path(self) -> Path:
        if self.fixture_dir is not None:
            return self.fixture_dir / self.fixture_filename
        return Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "datasets" / self.fixture_filename

    def iter_raw_records(self, raw_dir: str | Path | None = None) -> Iterable[dict[str, Any]]:
        path = Path(raw_dir) if raw_dir is not None else self.fixture_path()
        if path.is_dir():
            path = path / self.fixture_filename
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)

    def load_examples(self, raw_dir: str | Path | None = None) -> list[PolymerExample]:
        return [self.normalize_record(record) for record in self.iter_raw_records(raw_dir)]

    @abstractmethod
    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        """Convert a raw record into a normalized example."""

    def _build_example(
        self,
        *,
        source_record_id: str,
        pselfies: str | None = None,
        psmiles: str | None = None,
        bigsmiles: str | None = None,
        polymer_name: str | None = None,
        architecture_type: ArchitectureType = ArchitectureType.unknown,
        properties: list[PropertySlot] | None = None,
        process: dict[str, Any] | None = None,
        text: dict[str, Any] | None = None,
        provenance_type: ProvenanceType = ProvenanceType.fixture,
        source_quality: SourceQuality = SourceQuality.unknown,
        publication_year: int | None = None,
        raw_payload: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> PolymerExample:
        provenance = SourceProvenance(
            source_name=self.dataset_name,
            source_record_id=source_record_id,
            provenance_type=provenance_type,
            source_quality=source_quality,
            publication_year=publication_year,
            raw_payload=raw_payload,
        )
        text = text or {}
        process = process or {}
        return PolymerExample(
            example_id=f"{self.dataset_name}:{source_record_id}",
            source_name=self.dataset_name,
            source_record_id=source_record_id,
            provenance_type=provenance_type,
            source_quality=source_quality,
            task_candidates=self._task_candidates(pselfies=pselfies, psmiles=psmiles, bigsmiles=bigsmiles, properties=properties),
            structure={
                "pselfies": pselfies,
                "psmiles": psmiles,
                "bigsmiles": bigsmiles,
                "architecture_type": architecture_type,
            },
            properties=properties or [],
            process=process,
            text=text,
            provenance=provenance,
            raw_payload=raw_payload,
            extra=extra or {},
        )

    def _task_candidates(
        self,
        *,
        pselfies: str | None,
        psmiles: str | None,
        bigsmiles: str | None,
        properties: list[PropertySlot] | None,
    ) -> list[str]:
        candidates = []
        if pselfies or psmiles or bigsmiles:
            candidates.append(TaskType.STRUCT_TO_PROP.value)
            if properties:
                candidates.append(TaskType.PROP_TO_STRUCT.value)
            candidates.append(TaskType.PARTIAL_TO_STRUCT.value)
        if pselfies and psmiles:
            candidates.append(TaskType.REP_TRANSLATE.value)
        if properties:
            candidates.append(TaskType.COMPLETE_MISSING.value)
        return sorted(set(candidates))

    @staticmethod
    def _property_slot(
        name: str,
        value: float | str | bool | None,
        *,
        property_type: PropertyType = PropertyType.continuous,
        units: str | None = None,
        conditions: dict[str, Any] | None = None,
        method: str | None = None,
        uncertainty: float | str | None = None,
        validity_flag: bool | None = None,
    ) -> PropertySlot:
        return PropertySlot(
            property_name=name,
            property_type=property_type,
            value=value,
            units=units,
            conditions=conditions or {},
            method=method,
            uncertainty=uncertainty,
            validity_flag=validity_flag,
        )
