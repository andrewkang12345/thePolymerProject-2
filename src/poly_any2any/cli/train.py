from __future__ import annotations

import json
from pathlib import Path

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import build_mixture_artifacts, output_root
from poly_any2any.schema.io import read_examples_parquet
from poly_any2any.training import run_training


def run_train_from_cfg(cfg) -> dict[str, str | float]:
    artifacts = build_mixture_artifacts(cfg)
    examples = [example for example in read_examples_parquet(artifacts["mixture_path"]) if example.dataset_split == "train"]
    train_dir = output_root(cfg) / "train" / str(cfg.data.name)
    result = run_training(cfg=cfg, examples=examples, output_dir=train_dir, seed=int(cfg.runtime.seed))
    (Path(train_dir) / "train_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _run(cfg) -> int:
    result = run_train_from_cfg(cfg)
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    return _run(load_config())
