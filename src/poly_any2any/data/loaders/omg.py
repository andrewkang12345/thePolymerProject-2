"""Open Macromolecular Genome loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, build_properties, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class OMGLoader(FixtureBackedDatasetLoader):
    dataset_name = "OMG"
    fixture_filename = "omg.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties = build_properties(
            [
                {
                    "property_name": "Tg",
                    "property_type": PropertyType.continuous,
                    "value": raw_record.get("Tg"),
                    "units": "C",
                    "conditions": {"measurement": raw_record.get("measurement", "experimental")},
                    "method": raw_record.get("method", "literature"),
                    "validity_flag": raw_record.get("Tg") is not None,
                },
                {
                    "property_name": "conductivity",
                    "property_type": PropertyType.continuous,
                    "value": raw_record.get("conductivity"),
                    "units": "S/cm",
                    "conditions": {},
                    "method": raw_record.get("method", "literature"),
                    "validity_flag": raw_record.get("conductivity") is not None,
                },
            ]
        )
        return self._build_example(
            source_record_id=str(raw_record["id"]),
            pselfies=raw_record.get("pselfies"),
            psmiles=raw_record.get("psmiles"),
            polymer_name=raw_record.get("polymer_name"),
            architecture_type=architecture_from_text(raw_record.get("architecture")),
            properties=properties,
            process={
                "polymerization_route": raw_record.get("route"),
                "processing_method": raw_record.get("processing_method"),
            },
            text={
                "polymer_name": raw_record.get("polymer_name"),
                "monomer_names": normalize_list(raw_record.get("monomer_names")),
                "description": raw_record.get("description"),
                "constraints": normalize_list(raw_record.get("constraints")),
            },
            source_quality=SourceQuality.medium,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
