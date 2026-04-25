"""Khazana loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, build_properties, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class KhazanaLoader(FixtureBackedDatasetLoader):
    dataset_name = "Khazana"
    fixture_filename = "khazana.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties = build_properties(
            [
                {
                    "property_name": "Tg",
                    "property_type": PropertyType.continuous,
                    "value": raw_record.get("Tg_c"),
                    "units": "C",
                    "conditions": {"solvent": raw_record.get("solvent")},
                    "method": raw_record.get("method", "curated"),
                    "validity_flag": raw_record.get("Tg_c") is not None,
                },
                {
                    "property_name": "dielectric_constant",
                    "property_type": PropertyType.continuous,
                    "value": raw_record.get("dielectric_constant"),
                    "units": "-",
                    "conditions": {"frequency": raw_record.get("frequency", "1kHz")},
                    "method": raw_record.get("method", "curated"),
                    "validity_flag": raw_record.get("dielectric_constant") is not None,
                },
            ]
        )
        return self._build_example(
            source_record_id=str(raw_record["id"]),
            psmiles=raw_record.get("psmiles"),
            bigsmiles=raw_record.get("bigsmiles"),
            polymer_name=raw_record.get("polymer_name"),
            architecture_type=architecture_from_text(raw_record.get("architecture")),
            properties=properties,
            process={
                "catalyst": raw_record.get("catalyst"),
                "solvent": raw_record.get("solvent"),
                "reaction_temperature": raw_record.get("temperature"),
            },
            text={
                "polymer_name": raw_record.get("polymer_name"),
                "monomer_names": normalize_list(raw_record.get("monomer_names")),
                "application_prompt": raw_record.get("application_prompt"),
            },
            source_quality=SourceQuality.high,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
