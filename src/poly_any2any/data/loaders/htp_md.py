"""HTP-MD loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, build_properties, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class HTPMDLoader(FixtureBackedDatasetLoader):
    dataset_name = "HTP-MD"
    fixture_filename = "htp_md.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties = build_properties(
            [
                {
                    "property_name": "Tg",
                    "property_type": PropertyType.continuous,
                    "value": raw_record.get("Tg"),
                    "units": "C",
                    "conditions": {"method": raw_record.get("method", "simulation")},
                    "method": raw_record.get("method", "simulation"),
                    "validity_flag": raw_record.get("Tg") is not None,
                },
                {
                    "property_name": "modulus",
                    "property_type": PropertyType.continuous,
                    "value": raw_record.get("modulus"),
                    "units": "GPa",
                    "conditions": {"temperature": raw_record.get("temperature", "25C")},
                    "method": raw_record.get("method", "simulation"),
                    "validity_flag": raw_record.get("modulus") is not None,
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
                "annealing": raw_record.get("annealing"),
                "curing": raw_record.get("curing"),
            },
            text={
                "polymer_name": raw_record.get("polymer_name"),
                "description": raw_record.get("description"),
                "constraints": normalize_list(raw_record.get("constraints")),
            },
            source_quality=SourceQuality.medium,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
