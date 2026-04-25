"""PI1M loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class PI1MLoader(FixtureBackedDatasetLoader):
    dataset_name = "PI1M"
    fixture_filename = "pi1m.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        sa_score = raw_record.get("sa_score", raw_record.get("SA Score"))
        properties = []
        if sa_score is not None:
            properties.append(
                self._property_slot(
                    "sa_score",
                    sa_score,
                    property_type=PropertyType.continuous,
                    units="-",
                    method="benchmark",
                    validity_flag=True,
                )
            )
        return self._build_example(
            source_record_id=str(raw_record.get("id", raw_record.get("monomer_id", raw_record.get("SMILES", "0")))),
            pselfies=raw_record.get("pselfies"),
            psmiles=raw_record.get("psmiles", raw_record.get("SMILES")),
            polymer_name=raw_record.get("polymer_name"),
            architecture_type=architecture_from_text(raw_record.get("architecture")),
            properties=properties,
            text={
                "polymer_name": raw_record.get("polymer_name"),
                "monomer_names": normalize_list(raw_record.get("monomer_names")),
                "application_prompt": raw_record.get("application_prompt"),
                "description": raw_record.get("description"),
            },
            source_quality=SourceQuality.low,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
