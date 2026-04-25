"""Toy normalized fixture loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from poly_any2any.data.normalization.models import PolymerExample


class ToyFixtureLoader:
    dataset_name = "toy_fixture"
    fixture_filename = "polymer_examples.jsonl"

    def __init__(self, fixture_dir: str | Path | None = None) -> None:
        self.fixture_dir = Path(fixture_dir) if fixture_dir is not None else None

    def fixture_path(self) -> Path:
        if self.fixture_dir is not None:
            return self.fixture_dir / self.fixture_filename
        return Path(__file__).resolve().parents[4] / "tests" / "fixtures" / self.fixture_filename

    def iter_raw_records(self, raw_dir: str | Path | None = None) -> list[dict[str, Any]]:
        path = Path(raw_dir) if raw_dir is not None else self.fixture_path()
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def load_examples(self, raw_dir: str | Path | None = None) -> list[PolymerExample]:
        return [PolymerExample.model_validate(record) for record in self.iter_raw_records(raw_dir)]
