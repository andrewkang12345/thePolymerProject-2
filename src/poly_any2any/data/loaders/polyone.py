"""polyOne loader."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Iterable

import pandas as pd

from poly_any2any.data.loaders._shared import build_properties
from poly_any2any.data.loaders.base import FixtureBackedDatasetLoader
from poly_any2any.data.normalization.models import PolymerExample, PropertyType, ProvenanceType, SourceQuality


POLYONE_PROPERTY_UNITS = {
    "Egc": "eV",
    "Egb": "eV",
    "Eib": "eV",
    "CED": "J/cm3",
    "Ei": "eV",
    "Eea": "eV",
    "nc": None,
    "ne": None,
    "epse_6.0": None,
    "epsc": None,
    "epse_3.0": None,
    "epse_1.78": None,
    "epse_15.0": None,
    "epse_4.0": None,
    "epse_5.0": None,
    "epse_2.0": None,
    "epse_9.0": None,
    "epse_7.0": None,
    "TSb": "MPa",
    "TSy": "MPa",
    "epsb": "%",
    "YM": "MPa",
    "permCH4": "Barrer",
    "permCO2": "Barrer",
    "permH2": "Barrer",
    "permO2": "Barrer",
    "permN2": "Barrer",
    "permHe": "Barrer",
    "Eat": "eV",
    "rho": "g/cm3",
    "LOI": "%",
    "Xc": "%",
    "Xe": "%",
    "Cp": "J/gK",
    "Td": "K",
    "Tg": "K",
    "Tm": "K",
}


def _proxy_pselfies_from_psmiles(psmiles: str | None) -> str | None:
    if not psmiles:
        return None
    from poly_any2any.utils import p1m_src_path
    p1m_src = p1m_src_path()
    if p1m_src.exists() and str(p1m_src) not in sys.path:
        sys.path.insert(0, str(p1m_src))
    try:
        from p1m_pretrain.pselfies import proxy_pselfies_from_psmiles
    except Exception:
        return None
    return proxy_pselfies_from_psmiles(str(psmiles))


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_record(row: dict[str, Any]) -> dict[str, Any]:
    return {key: None if _is_missing(value) else value for key, value in row.items()}


class PolyOneLoader(FixtureBackedDatasetLoader):
    dataset_name = "polyOne"
    fixture_filename = "polyone.jsonl"
    PROPERTY_UNITS = POLYONE_PROPERTY_UNITS
    max_records: int | None = None

    def iter_raw_records(self, raw_dir: str | Path | None = None) -> Iterable[dict[str, Any]]:
        path = Path(raw_dir) if raw_dir is not None else self.fixture_path()
        if path.is_dir():
            jsonl_path = path / self.fixture_filename
            if jsonl_path.exists():
                with jsonl_path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if line:
                            yield json.loads(line)
                return
            parquet_paths = sorted((path / "original").glob("polyOne_*.parquet"))
            records_seen = 0
            for parquet_path in parquet_paths:
                frame = pd.read_parquet(parquet_path)
                for index, row in enumerate(frame.to_dict(orient="records"), start=1):
                    if self.max_records is not None and records_seen >= self.max_records:
                        return
                    records_seen += 1
                    yield {
                        "_record_id": f"{parquet_path.stem}:{index}",
                        **_clean_record(row),
                    }
                del frame
            return
        yield from super().iter_raw_records(raw_dir)

    def normalize_record(self, raw_record: dict[str, Any]) -> PolymerExample:
        properties_payload: list[dict[str, Any]] = []
        for key, units in self.PROPERTY_UNITS.items():
            value = raw_record.get(key)
            if _is_missing(value):
                continue
            properties_payload.append(
                {
                    "property_name": key,
                    "property_type": PropertyType.continuous,
                    "value": value,
                    "units": units,
                    "conditions": {},
                    "method": "predicted",
                    "provenance_type": ProvenanceType.predicted,
                    "validity_flag": True,
                }
            )
        psmiles = raw_record.get("smiles")
        pselfies = raw_record.get("pselfies") or _proxy_pselfies_from_psmiles(psmiles)
        return self._build_example(
            source_record_id=str(
                raw_record.get("id", raw_record.get("_record_id", raw_record.get("smiles", "0")))
            ),
            psmiles=psmiles,
            pselfies=pselfies,
            properties=build_properties(properties_payload),
            text={
                "description": "polyOne public parquet record",
            },
            provenance_type=ProvenanceType.predicted,
            source_quality=SourceQuality.medium,
            raw_payload=raw_record,
        )


class PolyOne100MLoader(PolyOneLoader):
    dataset_name = "polyOne_100m"


class PolyOne1MLoader(PolyOne100MLoader):
    dataset_name = "polyOne_1m"
    max_records = 1_000_000
