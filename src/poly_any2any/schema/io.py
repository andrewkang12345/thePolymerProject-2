from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from poly_any2any.data.normalization.models import PolymerExample

JSON_COLUMNS = [
    "task_candidates",
    "structure",
    "properties",
    "process",
    "text",
    "optional_modalities",
    "provenance",
    "retrieval_metadata",
    "raw_payload",
    "raw_text_snippets",
    "metadata",
    "extra",
]


def example_to_row(example: PolymerExample) -> dict[str, object]:
    row = {
        "example_id": example.example_id,
        "source_name": example.source_name,
        "source_record_id": example.source_record_id,
        "provenance_type": example.provenance_type.value,
        "source_quality": example.source_quality.value,
        "dataset_split": example.dataset_split,
    }
    dump = example.model_dump(mode="json")
    for column in JSON_COLUMNS:
        row[column] = json.dumps(dump[column], sort_keys=True)
    return row


def row_to_example(row: dict[str, object]) -> PolymerExample:
    payload: dict[str, object] = {
        "example_id": row["example_id"],
        "source_name": row["source_name"],
        "source_record_id": row["source_record_id"],
        "provenance_type": row["provenance_type"],
        "source_quality": row["source_quality"],
        "dataset_split": row.get("dataset_split"),
    }
    for column in JSON_COLUMNS:
        raw_value = row.get(column) or "null"
        payload[column] = json.loads(str(raw_value))
    return PolymerExample.model_validate(payload)


def write_examples_parquet(examples: Iterable[PolymerExample], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(example_to_row(example) for example in examples)
    frame.to_parquet(output, index=False)
    return output


def read_examples_parquet(path: str | Path) -> list[PolymerExample]:
    frame = pd.read_parquet(path)
    return [row_to_example(row) for row in frame.to_dict(orient="records")]


def write_examples_jsonl(examples: Iterable[PolymerExample], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(example.model_dump_json())
            handle.write("\n")
    return output


def read_examples_jsonl(path: str | Path) -> list[PolymerExample]:
    records: list[PolymerExample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(PolymerExample.model_validate_json(line))
    return records
