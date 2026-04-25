"""PolyMetriX loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders._shared import architecture_from_text, build_properties, normalize_list
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class PolyMetriXLoader(FixtureBackedDatasetLoader):
    dataset_name = "PolyMetriX"
    fixture_filename = "polymetrix.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties_payload: list[dict[str, Any]] = []
        mn_value = raw_record.get("mn")
        if mn_value is not None:
            properties_payload.append(
                {
                    "property_name": "Mn",
                    "property_type": PropertyType.continuous,
                    "value": mn_value,
                    "units": "g/mol",
                    "conditions": {},
                    "method": raw_record.get("method", "descriptor"),
                    "validity_flag": True,
                }
            )
        dispersity = raw_record.get("dispersity")
        if dispersity is not None:
            properties_payload.append(
                {
                    "property_name": "dispersity",
                    "property_type": PropertyType.continuous,
                    "value": dispersity,
                    "units": "-",
                    "conditions": {},
                    "method": raw_record.get("method", "descriptor"),
                    "validity_flag": True,
                }
            )
        tg_k = raw_record.get("tg_k", raw_record.get("Tg_k", raw_record.get("labels.Exp_Tg(K)")))
        if tg_k is not None:
            properties_payload.append(
                {
                    "property_name": "Tg",
                    "property_type": PropertyType.continuous,
                    "value": tg_k,
                    "units": "K",
                    "conditions": {},
                    "method": raw_record.get("meta.source", raw_record.get("method", "curated")),
                    "uncertainty": raw_record.get("meta.std", raw_record.get("std")),
                    "validity_flag": True,
                }
            )
        properties = build_properties(properties_payload)
        return self._build_example(
            source_record_id=str(raw_record.get("id", raw_record.get("PSMILES", "0"))),
            psmiles=raw_record.get("psmiles", raw_record.get("PSMILES")),
            polymer_name=raw_record.get("polymer_name", raw_record.get("meta.polymer")),
            architecture_type=architecture_from_text(raw_record.get("architecture")),
            properties=properties,
            process={
                "polymerization_route": raw_record.get("route"),
            },
            text={
                "polymer_name": raw_record.get("polymer_name", raw_record.get("meta.polymer")),
                "monomer_names": normalize_list(raw_record.get("monomer_names")),
                "description": raw_record.get("description", raw_record.get("meta.source")),
            },
            source_quality=SourceQuality.medium,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
