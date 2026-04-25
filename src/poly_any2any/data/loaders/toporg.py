"""ToPoRg loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, build_properties, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class ToPoRgLoader(FixtureBackedDatasetLoader):
    dataset_name = "ToPoRg"
    fixture_filename = "toporg.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties_payload: list[dict[str, Any]] = []
        rg2 = raw_record.get("rg2", raw_record.get("Rg2"))
        if rg2 is not None:
            properties_payload.append(
                {
                    "property_name": "Rg2",
                    "property_type": PropertyType.continuous,
                    "value": rg2,
                    "units": "arb",
                    "conditions": {},
                    "method": "simulation",
                    "validity_flag": True,
                }
            )
        sequence_length = raw_record.get("sequence_length", raw_record.get("Number of nodes"))
        if sequence_length is not None:
            properties_payload.append(
                {
                    "property_name": "sequence_length",
                    "property_type": PropertyType.continuous,
                    "value": sequence_length,
                    "units": "repeat_units",
                    "conditions": {},
                    "method": "curated",
                    "validity_flag": True,
                }
            )
        properties = build_properties(properties_payload)
        return self._build_example(
            source_record_id=str(raw_record.get("id", raw_record.get("Unnamed: 0", "0"))),
            psmiles=raw_record.get("psmiles", raw_record.get("Smiles")),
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
                "description": raw_record.get("description", raw_record.get("Topology")),
            },
            source_quality=SourceQuality.medium,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
