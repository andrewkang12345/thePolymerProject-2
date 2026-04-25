from __future__ import annotations

import json

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import build_mixture_artifacts, output_root
from poly_any2any.retrieval import build_retrieval_index
from poly_any2any.schema.io import read_examples_parquet


def _run(cfg) -> int:
    artifacts = build_mixture_artifacts(cfg)
    examples = read_examples_parquet(artifacts["mixture_path"])
    embeddings = {}
    for example in examples:
        canonical = example.canonical_structure() or example.example_id
        vector = [float(len(canonical)), float(len(example.properties)), float(len(example.text.constraints))]
        embeddings[example.example_id] = vector
    index_path = output_root(cfg) / "retrieval" / f"{cfg.data.name}_index.json"
    result = build_retrieval_index(embeddings, output_path=index_path)
    print(json.dumps({"index_path": str(index_path), "num_entries": len(result.ids)}, indent=2))
    return 0


def main() -> int:
    return _run(load_config())
