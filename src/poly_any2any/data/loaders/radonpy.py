"""RadonPy loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import build_properties
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, ProvenanceType, SourceQuality


class RadonPyLoader(FixtureBackedDatasetLoader):
    dataset_name = "RadonPy"
    fixture_filename = "radonpy.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties_payload: list[dict[str, Any]] = []
        property_specs = [
            ("density", "g/cm3"),
            ("Rg", "arb"),
            ("dielectric_const_dc", "-"),
            ("refractive_index", "-"),
            ("thermal_conductivity", "W/mK"),
            ("bulk_modulus", "Pa"),
            ("Mn", "g/mol"),
        ]
        for key, units in property_specs:
            value = raw_record.get(key)
            if value is None:
                continue
            properties_payload.append(
                {
                    "property_name": key,
                    "property_type": PropertyType.continuous,
                    "value": value,
                    "units": units,
                    "conditions": {
                        "temperature": raw_record.get("temp"),
                        "pressure": raw_record.get("press"),
                    },
                    "method": "simulation",
                    "provenance_type": ProvenanceType.simulated,
                    "validity_flag": True,
                }
            )
        return self._build_example(
            source_record_id=str(raw_record.get("monomer_ID", raw_record.get("id", "0"))),
            psmiles=raw_record.get("smiles"),
            properties=build_properties(properties_payload),
            text={
                "description": f"RadonPy {raw_record.get('polymer_class', 'polymer')} simulation record",
            },
            provenance_type=ProvenanceType.simulated,
            source_quality=SourceQuality.medium,
            raw_payload=raw_record,
        )
