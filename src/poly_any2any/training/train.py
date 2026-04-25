from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW

from poly_any2any.data.collator import PolyAny2AnyCollator
from poly_any2any.data.normalization.models import PolymerExample, TaskType
from poly_any2any.models.model import PolyAny2AnyModel
from poly_any2any.models.tokenization import TagTokenizer, build_tokenizer
from poly_any2any.schema.io import read_examples_jsonl
from poly_any2any.utils import p1m_src_path
from poly_any2any.tasks import build_task_instance
from poly_any2any.utils import seed_everything


def sample_task_name(example: PolymerExample, task_mixture: dict[str, float] | None = None, rng: random.Random | None = None) -> str:
    rng = rng or random.Random(0)
    candidate_names = [
        candidate.value if hasattr(candidate, "value") else str(candidate)
        for candidate in (example.task_candidates or [TaskType.COMPLETE_MISSING.value])
    ]
    if not task_mixture:
        return candidate_names[0]
    weights = [float(task_mixture.get(name.lower(), task_mixture.get(name, 0.0))) for name in candidate_names]
    if not any(weights):
        return candidate_names[0]
    return rng.choices(candidate_names, weights=weights, k=1)[0]


def build_tokenizer_for_tasks(task_instances: list[Any]) -> Any:
    tokenizer = build_tokenizer(
        special_tokens=[
            "<TASK:COMPLETE_MISSING>",
            "<TASK:STRUCT_TO_PROP>",
            "<TASK:PROP_TO_STRUCT>",
            "<TASK:PARTIAL_TO_STRUCT>",
            "<TASK:REP_TRANSLATE>",
            "<TASK:PROCESS_TO_PROP>",
            "<TASK:CONSTRAINED_DESIGN>",
            "<INPUTS>",
            "<REQUESTED_OUTPUTS>",
            "<OUTPUTS>",
            "<STRUCT_PSELFIES>",
            "<STRUCT_PSMILES>",
            "<STRUCT_BIGSMILES>",
            "<PROP",
            "</PROP>",
        ]
    )
    for task in task_instances:
        _ = tokenizer.encode(task.task_token or f"<TASK:{task.task_type}>")
    return tokenizer


def build_toy_batch(examples: list[PolymerExample]) -> tuple[dict[str, Any], Any]:
    task_instances = [build_task_instance(example, task_type="COMPLETE_MISSING") for example in examples]
    tokenizer = build_tokenizer_for_tasks(task_instances)
    collator = PolyAny2AnyCollator(tokenizer)
    return collator(task_instances), tokenizer


def prepare_training_batch(
    examples: list[PolymerExample],
    *,
    task_mixture: dict[str, float] | None = None,
    seed: int = 7,
    tokenizer: Any | None = None,
) -> tuple[dict[str, Any], Any, list[Any]]:
    rng = random.Random(seed)
    task_instances = [
        build_task_instance(example, task_type=sample_task_name(example, task_mixture=task_mixture, rng=rng))
        for example in examples
    ]
    tokenizer = tokenizer or build_tokenizer_for_tasks(task_instances)
    collator = PolyAny2AnyCollator(tokenizer)
    return collator(task_instances), tokenizer, task_instances


def train_one_epoch(
    *,
    model: PolyAny2AnyModel,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    max_steps: int = 1,
    num_steps: int | None = None,
    steps: int | None = None,
    **_: Any,
) -> dict[str, float]:
    step_count = num_steps or steps or max_steps
    if optimizer is None:
        optimizer = AdamW(model.parameters(), lr=1e-3)
    model.train()
    final_loss = 0.0
    for _step in range(step_count):
        optimizer.zero_grad()
        outputs = model(batch)
        loss = outputs["loss"]
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu().item())
    return {"loss": final_loss}


def run_training(
    *,
    cfg: Any | None = None,
    examples: list[PolymerExample] | None = None,
    output_dir: str | Path | None = None,
    seed: int = 7,
) -> dict[str, Any]:
    seed_everything(seed)
    if examples is None:
        fixture_path = Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "polymer_examples.jsonl"
        examples = read_examples_jsonl(fixture_path)
    task_mixture = None
    if cfg is not None and getattr(cfg, "task", None) is not None:
        task_mixture = dict(getattr(cfg.task, "task_mixture", {}))
    batch, tokenizer, task_instances = prepare_training_batch(examples[:3], task_mixture=task_mixture, seed=seed)
    model_cfg = getattr(cfg, "model", None)
    backbone_cfg = getattr(model_cfg, "backbone", None) if model_cfg else None
    decoding_cfg = getattr(model_cfg, "decoding", None) if model_cfg else None
    family = getattr(backbone_cfg, "family", "t5") if model_cfg else "t5"
    pretrained_name = (
        getattr(backbone_cfg, "pretrained_name", "t5-small") if model_cfg else "t5-small"
    )
    use_pretrained = bool(getattr(backbone_cfg, "use_pretrained", False)) if model_cfg else False
    model = PolyAny2AnyModel(
        tokenizer=tokenizer,
        use_pretrained=use_pretrained,
        family=family,
        backbone_name=pretrained_name,
        canonical_target=getattr(decoding_cfg, "canonical_structure", "pselfies") if decoding_cfg else "pselfies",
        max_new_tokens=int(getattr(decoding_cfg, "generation_max_new_tokens", 128)) if decoding_cfg else 128,
        p1m_src=str(getattr(backbone_cfg, "p1m_src", None) if backbone_cfg else None) or str(p1m_src_path()),
        scratch_variant=str(getattr(backbone_cfg, "scratch_variant", "tiny")) if backbone_cfg else "tiny",
        structure_max_length=int(getattr(backbone_cfg, "structure_max_length", 192)) if backbone_cfg else 192,
        translation_max_length=int(getattr(backbone_cfg, "translation_max_length", 160)) if backbone_cfg else 160,
    )
    max_epochs = int(getattr(getattr(cfg, "training", None), "max_epochs", 1)) if cfg is not None else 1
    train_metrics = train_one_epoch(model=model, batch=batch, max_steps=max_epochs)
    output = Path(output_dir) if output_dir is not None else Path.cwd() / "outputs" / "train"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "latest.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "tokenizer_vocab": tokenizer.get_vocab(),
            "special_tokens": getattr(tokenizer, "special_tokens", []),
            "canonical_target": model.canonical_target,
            "backbone_name": model.backbone_name,
            "family": model.family,
            "task_types": [task.task_type for task in task_instances],
        },
        checkpoint_path,
    )
    metrics_path = output / "train_metrics.json"
    metrics_path.write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
    return {"checkpoint_path": str(checkpoint_path), "metrics_path": str(metrics_path), **train_metrics}


def load_checkpoint(checkpoint_path: str | Path) -> tuple[PolyAny2AnyModel, TagTokenizer]:
    payload = torch.load(checkpoint_path, map_location="cpu")
    tokenizer = TagTokenizer.from_vocab(
        payload["tokenizer_vocab"],
        special_tokens=payload.get("special_tokens", []),
    )
    model = PolyAny2AnyModel(
        tokenizer=tokenizer,
        use_pretrained=False,
        backbone_name=payload.get("backbone_name", "t5-small"),
        family=payload.get("family", "t5"),
        canonical_target=payload.get("canonical_target", "pselfies"),
    )
    model.load_state_dict(payload["model_state_dict"])
    return model, tokenizer
