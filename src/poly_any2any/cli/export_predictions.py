from __future__ import annotations

import json

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import build_mixture_artifacts, output_root
from poly_any2any.evaluation import evaluate
from poly_any2any.schema.io import read_examples_parquet
from poly_any2any.training import load_checkpoint
from poly_any2any.training.train import prepare_training_batch


def _run(cfg) -> int:
    artifacts = build_mixture_artifacts(cfg)
    examples = [example for example in read_examples_parquet(artifacts["mixture_path"]) if example.dataset_split == "test"]
    batch, tokenizer, _tasks = prepare_training_batch(examples or read_examples_parquet(artifacts["mixture_path"])[:2], seed=int(cfg.runtime.seed))
    checkpoint = getattr(cfg, "checkpoint", None)
    if checkpoint:
        model, tokenizer = load_checkpoint(str(checkpoint))
        batch, _tokenizer, _tasks = prepare_training_batch(
            examples or read_examples_parquet(artifacts["mixture_path"])[:2],
            seed=int(cfg.runtime.seed),
            tokenizer=tokenizer,
        )
    else:
        from poly_any2any.models.model import PolyAny2AnyModel

        model = PolyAny2AnyModel(tokenizer=tokenizer, use_pretrained=False)
    result = evaluate(model=model, batch=batch, tokenizer=tokenizer)
    predictions_path = output_root(cfg) / "predictions" / f"{cfg.data.name}.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(str(predictions_path))
    return 0


def main() -> int:
    return _run(load_config())
