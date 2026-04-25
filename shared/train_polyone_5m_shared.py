#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SHARED = ROOT / "shared"
for path in (SRC, SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from poly_any2any.data.collator import PolyAny2AnyCollator
from poly_any2any.data.loaders.polyone import PolyOne100MLoader
from poly_any2any.data.normalization.models import PolymerExample
from poly_any2any.models.tokenization import build_tokenizer
from poly_any2any.tasks import MaskingConfig, build_task_instance
from poly_any2any.utils import seed_everything
from shared_model import SharedPolyAny2AnyModel


TASK_WEIGHTS = {
    "STRUCT_TO_PROP": 0.40,
    "PROP_TO_STRUCT": 0.45,
    "COMPLETE_MISSING": 0.15,
}


SPECIAL_TOKENS = [
    "<TASK:COMPLETE_MISSING>",
    "<TASK:STRUCT_TO_PROP>",
    "<TASK:PROP_TO_STRUCT>",
    "<TASK:PARTIAL_TO_STRUCT>",
    "<TASK:PROCESS_TO_PROP>",
    "<TASK:CONSTRAINED_DESIGN>",
    "<INPUTS>",
    "<REQUESTED_OUTPUTS>",
    "<OUTPUTS>",
    "<STRUCT_PSELFIES>",
    "<STRUCT_PSMILES>",
    "<STRUCT_BIGSMILES>",
]


@dataclass
class TrainConfig:
    run_name: str
    polyone_root: str
    pretrained_checkpoint: str
    output_dir: str
    max_records: int
    val_size: int
    batch_size: int
    effective_global_batch_size: int
    steps: int
    eval_every: int
    save_every: int
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    seed: int
    scratch_variant: str
    fusion_layers: int
    distributed: bool
    world_size: int


def _task_candidates(example: PolymerExample) -> list[str]:
    candidates = [
        candidate.value if hasattr(candidate, "value") else str(candidate)
        for candidate in example.task_candidates
    ]
    return [candidate for candidate in candidates if candidate in TASK_WEIGHTS]


def _choose_task(example: PolymerExample, rng: random.Random) -> str | None:
    candidates = _task_candidates(example)
    if not candidates:
        return None
    weights = [TASK_WEIGHTS[candidate] for candidate in candidates]
    return rng.choices(candidates, weights=weights, k=1)[0]


def _iter_examples(
    polyone_root: Path,
    *,
    max_records: int,
    skip_records: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> Iterable[PolymerExample]:
    loader = PolyOne100MLoader()
    for raw_index, raw_record in enumerate(loader.iter_raw_records(polyone_root)):
        if raw_index >= max_records:
            break
        if raw_index < skip_records:
            continue
        if (raw_index - skip_records) % world_size != rank:
            continue
        try:
            example = loader.normalize_record(raw_record)
        except Exception:
            continue
        if not example.structure.psmiles or not example.properties:
            continue
        yield example


def _build_tasks(
    examples: list[PolymerExample],
    *,
    rng: random.Random,
    masking_config: MaskingConfig,
) -> list[Any]:
    tasks = []
    for example in examples:
        task_name = _choose_task(example, rng)
        if task_name is None:
            continue
        tasks.append(
            build_task_instance(
                example,
                task_type=task_name,
                masking_config=masking_config,
                canonical_target="pselfies",
                rng=rng,
            )
        )
    return tasks


def _next_batch(
    iterator: Iterable[PolymerExample],
    *,
    batch_size: int,
    rng: random.Random,
    masking_config: MaskingConfig,
    collator: PolyAny2AnyCollator,
) -> dict[str, Any]:
    examples = list(itertools.islice(iterator, batch_size))
    if not examples:
        raise StopIteration
    tasks = _build_tasks(examples, rng=rng, masking_config=masking_config)
    if not tasks:
        raise StopIteration
    batch = collator(tasks)
    batch["task_indices"] = torch.arange(len(tasks), dtype=torch.long)
    return batch


def _move_tensor_values(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _metrics_from_outputs(outputs: dict[str, torch.Tensor]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in outputs.items():
        if torch.is_tensor(value) and value.numel() == 1:
            metrics[key] = float(value.detach().cpu())
    return metrics


def evaluate(
    *,
    model: SharedPolyAny2AnyModel,
    val_examples: list[PolymerExample],
    collator: PolyAny2AnyCollator,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    model.eval()
    rng = random.Random(seed)
    masking_config = MaskingConfig(property_dropout=0.0, structure_dropout=0.0)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    with torch.no_grad():
        for start in range(0, len(val_examples), batch_size):
            tasks = _build_tasks(
                val_examples[start : start + batch_size],
                rng=rng,
                masking_config=masking_config,
            )
            if not tasks:
                continue
            batch = collator(tasks)
            batch["task_indices"] = torch.arange(len(tasks), dtype=torch.long)
            batch = _move_tensor_values(batch, device)
            outputs = model(batch)
            for key, value in _metrics_from_outputs(outputs).items():
                totals[key] = totals.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
    if not totals:
        return {"val/loss": math.nan}
    return {f"val/{key}": totals[key] / max(counts.get(key, 1), 1) for key in totals}


def _save_checkpoint(
    path: Path,
    *,
    model: SharedPolyAny2AnyModel,
    optimizer: AdamW,
    config: TrainConfig,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    from poly_any2any.utils import p1m_root_path
    default_p1m = p1m_root_path()
    default_run = "polyany2any_shared_polyone5m_no_reptranslate_from_p1m_ddp_4gpu"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=default_run)
    parser.add_argument("--polyone-root", type=Path, default=ROOT / "data" / "raw" / "polyone_100m")
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=default_p1m / "outputs" / "polyone1m_dual_correctdeepchem_deep_selfiesmlm_vw1_tw1" / "latest.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "shared" / "outputs" / "train" / default_run)
    parser.add_argument("--max-records", type=int, default=5_000_000)
    parser.add_argument("--val-size", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128, help="Per-process batch size under torchrun/DDP.")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--scratch-variant", default="deep")
    parser.add_argument("--fusion-layers", type=int, default=2)
    parser.add_argument("--wandb-project", default="poly-any2any")
    parser.add_argument("--wandb-mode", default=None)
    return parser.parse_args()


def _distributed_context() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return distributed, rank, local_rank, world_size


def _cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main() -> int:
    args = parse_args()
    distributed, rank, local_rank, world_size = _distributed_context()
    is_rank0 = rank == 0
    seed_everything(args.seed + rank)
    total_train_records = max(args.max_records - args.val_size, 1)
    effective_global_batch_size = args.batch_size * world_size
    total_steps = args.steps or math.ceil(total_train_records / effective_global_batch_size)
    config = TrainConfig(
        run_name=args.run_name,
        polyone_root=str(args.polyone_root),
        pretrained_checkpoint=str(args.pretrained_checkpoint),
        output_dir=str(args.output_dir),
        max_records=args.max_records,
        val_size=args.val_size,
        batch_size=args.batch_size,
        effective_global_batch_size=effective_global_batch_size,
        steps=total_steps,
        eval_every=args.eval_every,
        save_every=args.save_every,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip_norm=args.gradient_clip_norm,
        seed=args.seed,
        scratch_variant=args.scratch_variant,
        fusion_layers=args.fusion_layers,
        distributed=distributed,
        world_size=world_size,
    )
    if is_rank0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    wandb = None
    if is_rank0:
        try:
            import wandb
        except Exception:
            wandb = None
    run = None
    if is_rank0 and wandb is not None:
        run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            mode=args.wandb_mode,
            dir=str(args.output_dir),
            config=asdict(config),
            reinit="finish_previous",
        )

    tokenizer = build_tokenizer(special_tokens=SPECIAL_TOKENS)
    collator = PolyAny2AnyCollator(tokenizer)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    raw_model = SharedPolyAny2AnyModel(
        tokenizer=tokenizer,
        family="p1m_shared",
        backbone_name="dual_correctdeepchem_pselfies_shared",
        scratch_variant=args.scratch_variant,
        pretrained_checkpoint=args.pretrained_checkpoint,
        structure_max_length=192,
        translation_max_length=160,
        max_new_tokens=96,
        fusion_layers=args.fusion_layers,
    ).to(device)
    trainable_parameters = [parameter for parameter in raw_model.parameters() if parameter.requires_grad]
    model: torch.nn.Module = raw_model
    if distributed:
        if is_rank0:
            print(f"Using DistributedDataParallel on {world_size} GPUs")
        model = DistributedDataParallel(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    elif torch.cuda.device_count() > 1:
        print("Multiple GPUs are visible, but this script uses one GPU unless launched with torchrun.")
    optimizer = AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    use_autocast = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_autocast else nullcontext()

    val_examples: list[PolymerExample] = []
    if is_rank0:
        val_examples = list(_iter_examples(args.polyone_root, max_records=args.val_size))
    example_iter = iter(
        _iter_examples(
            args.polyone_root,
            max_records=args.max_records,
            skip_records=args.val_size,
            rank=rank,
            world_size=world_size,
        )
    )
    train_rng = random.Random(args.seed + 1 + rank)
    masking_config = MaskingConfig(property_dropout=0.15, structure_dropout=0.0)
    best_val = math.inf
    progress_iter = range(1, total_steps + 1)
    progress = tqdm(progress_iter, desc=args.run_name) if is_rank0 else progress_iter

    for step in progress:
        try:
            batch = _next_batch(
                example_iter,
                batch_size=args.batch_size,
                rng=train_rng,
                masking_config=masking_config,
                collator=collator,
            )
        except StopIteration:
            break
        batch = _move_tensor_values(batch, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast_context:
            outputs = model(batch)
            if isinstance(outputs, dict) and outputs["loss"].ndim > 0:
                outputs = {
                    key: value.mean() if torch.is_tensor(value) and value.ndim > 0 else value
                    for key, value in outputs.items()
                }
            loss = outputs["loss"]
        if loss.requires_grad:
            loss.backward()
            if args.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, args.gradient_clip_norm)
            optimizer.step()

        train_metrics = {f"train/{key}": value for key, value in _metrics_from_outputs(outputs).items()}
        train_metrics["step"] = step
        if is_rank0:
            progress.set_postfix(loss=f"{train_metrics.get('train/loss', float('nan')):.3f}")
        if is_rank0 and run is not None and (step == 1 or step % 25 == 0):
            run.log(train_metrics, step=step)

        should_eval = step % args.eval_every == 0 or step == total_steps
        should_save = step % args.save_every == 0 or step == total_steps
        if is_rank0 and should_eval:
            val_metrics = evaluate(
                model=raw_model,
                val_examples=val_examples,
                collator=collator,
                batch_size=max(1, args.batch_size // 2),
                device=device,
                seed=args.seed + 10_000 + step,
            )
            val_metrics["step"] = step
            if run is not None:
                run.log(val_metrics, step=step)
            current_val = val_metrics.get("val/loss", math.inf)
            if current_val < best_val:
                best_val = current_val
                _save_checkpoint(args.output_dir / "best.pt", model=raw_model, optimizer=optimizer, config=config, metrics=val_metrics)
        if is_rank0 and should_save:
            _save_checkpoint(
                args.output_dir / "latest.pt",
                model=raw_model,
                optimizer=optimizer,
                config=config,
                metrics={"step": step, **train_metrics},
            )
        if distributed and (should_eval or should_save):
            dist.barrier()

    if run is not None:
        run.finish()
    _cleanup_distributed(distributed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
