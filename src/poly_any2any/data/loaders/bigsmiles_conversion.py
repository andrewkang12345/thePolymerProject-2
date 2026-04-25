"""BigSMILES conversion loader."""

from __future__ import annotations

from typing import Any

from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, SourceQuality


class BigSMILESConversionLoader(FixtureBackedDatasetLoader):
    dataset_name = "BigSMILESConversion"
    fixture_filename = "bigsmiles_conversion.jsonl"

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties = []
        tg_k = raw_record.get("Tg (K) exp")
        tg_c = raw_record.get("Tg (C)")
        if tg_k is not None:
            properties.append(
                self._property_slot(
                    "Tg",
                    tg_k,
                    property_type=PropertyType.continuous,
                    units="K",
                    method="literature",
                    validity_flag=True,
                )
            )
        elif tg_c is not None:
            properties.append(
                self._property_slot(
                    "Tg",
                    tg_c,
                    property_type=PropertyType.continuous,
                    units="C",
                    method="literature",
                    validity_flag=True,
                )
            )
        return self._build_example(
            source_record_id=str(raw_record.get("id", raw_record.get("Unnamed: 0", "0"))),
            psmiles=raw_record.get("psmiles", raw_record.get("SMILES")),
            pselfies=raw_record.get("pselfies"),
            bigsmiles=raw_record.get("bigsmiles", raw_record.get("BigSMILES")),
            polymer_name=raw_record.get("polymer_name", raw_record.get("Polymer")),
            properties=properties,
            text={
                "polymer_name": raw_record.get("polymer_name", raw_record.get("Polymer")),
                "description": raw_record.get("description"),
            },
            source_quality=SourceQuality.high,
            publication_year=raw_record.get("year"),
            raw_payload=raw_record,
        )
