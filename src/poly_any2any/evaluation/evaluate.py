from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from poly_any2any.models.model import PolyAny2AnyModel


def evaluate(
    *,
    model: PolyAny2AnyModel,
    batch: dict[str, Any],
    tokenizer: Any | None = None,
    collator: Any | None = None,
    **_: Any,
) -> dict[str, Any]:
    del collator
    model.eval()
    with torch.no_grad():
        outputs = model(batch)
        generated = model.generate(batch)
    decoded_predictions = []
    if tokenizer is not None:
        decoded_predictions = [tokenizer.decode(row, skip_special_tokens=True) for row in generated]
    return {
        "loss": float(outputs["loss"].detach().cpu().item()),
        "num_predictions": int(generated.shape[0]),
        "predictions": decoded_predictions,
    }


def run_evaluation(
    *,
    model: PolyAny2AnyModel,
    batch: dict[str, Any],
    tokenizer: Any | None = None,
    output_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    result = evaluate(model=model, batch=batch, tokenizer=tokenizer, **kwargs)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
