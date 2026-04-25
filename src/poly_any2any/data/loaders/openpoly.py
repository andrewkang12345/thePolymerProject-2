"""OpenPoly loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, build_properties, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class OpenPolyLoader(FixtureBackedDatasetLoader):
    dataset_name = "OpenPoly"
    fixture_filename = "openpoly.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        crystallinity_value = raw_record.get("crystallinity")
        if crystallinity_value is None:
            raw_crystallinity = raw_record.get("Crystallization_Tendency_percentage")
            if raw_crystallinity not in (None, ""):
                crystallinity_value = "crystalline" if float(raw_crystallinity) > 0 else "amorphous"
        properties_payload = [
            {
                "property_name": "modulus",
                "property_type": PropertyType.continuous,
                "value": raw_record.get("modulus", raw_record.get("Youngs_Modulus_MPa")),
                "units": "MPa",
                "conditions": {"temperature": raw_record.get("temperature", "25C")},
                "method": "benchmark",
                "validity_flag": raw_record.get("modulus", raw_record.get("Youngs_Modulus_MPa")) is not None,
            }
        ]
        if crystallinity_value is not None:
            properties_payload.append(
                {
                    "property_name": "crystallinity",
                    "property_type": PropertyType.categorical,
                    "value": crystallinity_value,
                    "categorical_value": crystallinity_value,
                    "units": None,
                    "conditions": {},
                    "method": "benchmark",
                    "validity_flag": True,
                }
            )
        properties = build_properties(properties_payload)
        return self._build_example(
            source_record_id=str(raw_record["id"]),
            pselfies=raw_record.get("pselfies"),
            psmiles=raw_record.get("psmiles", raw_record.get("PSMILES")),
            polymer_name=raw_record.get("polymer_name", raw_record.get("Name")),
            architecture_type=architecture_from_text(raw_record.get("architecture")),
            properties=properties,
            process={
                "processing_method": raw_record.get("processing_method"),
                "annealing": raw_record.get("annealing"),
            },
            text={
                "polymer_name": raw_record.get("polymer_name", raw_record.get("Name")),
                "description": raw_record.get("description", raw_record.get("Reference")),
                "constraints": normalize_list(raw_record.get("constraints")),
            },
            source_quality=SourceQuality.high,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
