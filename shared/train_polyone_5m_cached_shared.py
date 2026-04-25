#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SHARED = ROOT / "shared"
for path in (SRC, SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from poly_any2any.models.tokenization import build_tokenizer
from poly_any2any.utils import seed_everything
from shared_model import SharedPolyAny2AnyModel


STRUCT_TO_PROP = 0
PROP_TO_STRUCT = 1
PARTIAL_TO_STRUCT = 2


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
    cache_dir: str
    pretrained_checkpoint: str
    resume_from: str | None
    output_dir: str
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
    property_dropout: float
    partial_structure_mask_probability: float
    struct_to_prop_fraction: float
    prop_to_struct_fraction: float
    partial_to_struct_fraction: float
    distributed: bool
    world_size: int


class CachedTensorBatchDataset(IterableDataset):
    def __init__(
        self,
        *,
        cache_dir: Path,
        batch_size: int,
        rank: int,
        world_size: int,
        seed: int,
        shuffle_shards: bool,
        task_template: list[int],
    ) -> None:
        super().__init__()
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.shuffle_shards = shuffle_shards
        self.task_template = torch.tensor(task_template, dtype=torch.long)
        self.shards = sorted(cache_dir.glob("shard_*.pt"))
        if not self.shards:
            raise FileNotFoundError(f"No cache shards found in {cache_dir}")

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1
        shards = list(self.shards)
        rng = random.Random(self.seed + self.rank * 1009 + worker_id)
        if self.shuffle_shards:
            rng.shuffle(shards)
        local_shards = [shard for index, shard in enumerate(shards) if index % self.world_size == self.rank]
        local_shards = [shard for index, shard in enumerate(local_shards) if index % num_workers == worker_id]
        for shard in local_shards:
            payload = torch.load(shard, map_location="cpu", weights_only=False)
            size = int(payload["structure_input_ids"].shape[0])
            order = torch.randperm(size, generator=torch.Generator().manual_seed(rng.randrange(2**31)))
            for start in range(0, size - self.batch_size + 1, self.batch_size):
                indices = order[start : start + self.batch_size]
                batch = {key: value.index_select(0, indices) for key, value in payload.items()}
                task_kind = self.task_template.index_select(
                    0,
                    torch.randperm(self.batch_size, generator=torch.Generator().manual_seed(rng.randrange(2**31))),
                )
                batch["task_kind"] = task_kind
                batch["task_ids"] = task_kind.clone()
                batch["cached_tensor_batch"] = torch.ones(1, dtype=torch.uint8)
                yield batch
            del payload


def _weighted_counts(batch_size: int, fractions: list[float]) -> list[int]:
    total = sum(max(value, 0.0) for value in fractions)
    if total <= 0:
        raise ValueError("Task fractions must sum to a positive value.")
    normalized = [max(value, 0.0) / total for value in fractions]
    counts = [int(math.floor(batch_size * value)) for value in normalized]
    remainder = batch_size - sum(counts)
    if remainder > 0:
        remainders = sorted(
            (
                ((batch_size * value) - count, index)
                for index, (value, count) in enumerate(zip(normalized, counts, strict=True))
            ),
            reverse=True,
        )
        for _fractional, index in remainders[:remainder]:
            counts[index] += 1
    return counts


def _build_task_template(
    batch_size: int,
    *,
    struct_to_prop_fraction: float,
    prop_to_struct_fraction: float,
    partial_to_struct_fraction: float,
) -> list[int]:
    counts = _weighted_counts(
        batch_size,
        [struct_to_prop_fraction, prop_to_struct_fraction, partial_to_struct_fraction],
    )
    template = (
        [STRUCT_TO_PROP] * counts[0]
        + [PROP_TO_STRUCT] * counts[1]
        + [PARTIAL_TO_STRUCT] * counts[2]
    )
    if len(template) != batch_size:
        raise ValueError(f"Task template length mismatch: expected {batch_size}, got {len(template)}")
    return template


def _move_tensor_values(
    batch: dict[str, Any],
    device: torch.device,
    *,
    property_dropout: float,
    partial_structure_mask_probability: float,
    structure_mask_token_id: int,
    structure_special_token_ids: set[int],
) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    property_mask = moved["property_mask"].bool()
    task_kind = moved["task_kind"].long()
    prop_task = (task_kind.eq(PROP_TO_STRUCT) | task_kind.eq(PARTIAL_TO_STRUCT)).unsqueeze(1)
    moved["property_dropout_mask"] = (
        torch.rand(property_mask.shape, device=device).lt(property_dropout) & property_mask & prop_task
    )
    if partial_structure_mask_probability > 0:
        partial_task = task_kind.eq(PARTIAL_TO_STRUCT).unsqueeze(1)
        if bool(partial_task.any()):
            structure_ids = moved["structure_input_ids"].long()
            structure_attention = moved["structure_attention_mask"].bool()
            special_mask = torch.zeros_like(structure_attention, dtype=torch.bool)
            for token_id in structure_special_token_ids:
                special_mask |= structure_ids.eq(int(token_id))
            candidate_mask = structure_attention & partial_task & ~special_mask
            if bool(candidate_mask.any()):
                masked_positions = torch.rand(candidate_mask.shape, device=device).lt(partial_structure_mask_probability) & candidate_mask
                if bool(masked_positions.any()):
                    structure_ids = structure_ids.clone()
                    structure_ids[masked_positions] = int(structure_mask_token_id)
                    moved["structure_input_ids"] = structure_ids
    return moved


def _metrics_from_outputs(outputs: dict[str, torch.Tensor]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in outputs.items():
        if torch.is_tensor(value) and value.numel() == 1:
            metrics[key] = float(value.detach().cpu())
    return metrics


def evaluate(
    *,
    model: SharedPolyAny2AnyModel,
    cache_dir: Path,
    batch_size: int,
    device: torch.device,
    seed: int,
    max_batches: int = 32,
    struct_to_prop_fraction: float,
    prop_to_struct_fraction: float,
    partial_to_struct_fraction: float,
    property_dropout: float,
    partial_structure_mask_probability: float,
    structure_mask_token_id: int,
    structure_special_token_ids: set[int],
) -> dict[str, float]:
    model.eval()
    task_template = _build_task_template(
        batch_size,
        struct_to_prop_fraction=struct_to_prop_fraction,
        prop_to_struct_fraction=prop_to_struct_fraction,
        partial_to_struct_fraction=partial_to_struct_fraction,
    )
    dataset = CachedTensorBatchDataset(
        cache_dir=cache_dir,
        batch_size=batch_size,
        rank=0,
        world_size=1,
        seed=seed,
        shuffle_shards=False,
        task_template=task_template,
    )
    loader = DataLoader(dataset, batch_size=None, num_workers=2, prefetch_factor=2, persistent_workers=True, pin_memory=True)
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            batch = _move_tensor_values(
                batch,
                device,
                property_dropout=property_dropout,
                partial_structure_mask_probability=partial_structure_mask_probability,
                structure_mask_token_id=structure_mask_token_id,
                structure_special_token_ids=structure_special_token_ids,
            )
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
    default_run = "polyany2any_shared_polyone5m_cached_no_reptranslate_ddp_4gpu"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=default_run)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "shared" / "cache" / "polyone5m_tensor_v1")
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        default=default_p1m / "outputs" / "polyone1m_dual_correctdeepchem_deep_selfiesmlm_vw1_tw1" / "latest.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "shared" / "outputs" / "train" / default_run)
    parser.add_argument("--batch-size", type=int, default=224)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--scratch-variant", default="deep")
    parser.add_argument("--fusion-layers", type=int, default=2)
    parser.add_argument("--property-dropout", type=float, default=0.15)
    parser.add_argument("--partial-structure-mask-probability", type=float, default=0.15)
    parser.add_argument("--struct-to-prop-fraction", type=float, default=0.50)
    parser.add_argument("--prop-to-struct-fraction", type=float, default=0.25)
    parser.add_argument("--partial-to-struct-fraction", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--wandb-project", default="poly-any2any")
    parser.add_argument("--wandb-mode", default="online")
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


def _load_checkpoint(
    path: Path,
    *,
    model: SharedPolyAny2AnyModel,
    optimizer: AdamW | None = None,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload


def _resume_step(payload: dict[str, Any]) -> int:
    metrics = payload.get("metrics", {})
    if isinstance(metrics, dict) and metrics.get("step") is not None:
        return int(metrics["step"])
    if payload.get("step") is not None:
        return int(payload["step"])
    return 0


def _existing_best_val(output_dir: Path, resume_from: Path | None) -> float:
    candidates: list[Path] = [output_dir / "best.pt"]
    if resume_from is not None:
        candidates.append(resume_from.parent / "best.pt")
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            payload = torch.load(candidate, map_location="cpu", weights_only=False)
        except Exception:
            continue
        metrics = payload.get("metrics", {})
        if isinstance(metrics, dict) and metrics.get("val/loss") is not None:
            return float(metrics["val/loss"])
    return math.inf


def main() -> int:
    args = parse_args()
    distributed, rank, local_rank, world_size = _distributed_context()
    is_rank0 = rank == 0
    seed_everything(args.seed + rank)
    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    train_records = int(manifest["num_records"])
    effective_global_batch_size = args.batch_size * world_size
    total_steps = args.steps or math.ceil(train_records / effective_global_batch_size)
    config = TrainConfig(
        run_name=args.run_name,
        cache_dir=str(args.cache_dir),
        pretrained_checkpoint=str(args.pretrained_checkpoint),
        resume_from=str(args.resume_from) if args.resume_from is not None else None,
        output_dir=str(args.output_dir),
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
        property_dropout=args.property_dropout,
        partial_structure_mask_probability=args.partial_structure_mask_probability,
        struct_to_prop_fraction=args.struct_to_prop_fraction,
        prop_to_struct_fraction=args.prop_to_struct_fraction,
        partial_to_struct_fraction=args.partial_to_struct_fraction,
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
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    raw_model = SharedPolyAny2AnyModel(
        tokenizer=tokenizer,
        family="p1m_shared",
        backbone_name="dual_correctdeepchem_pselfies_shared",
        scratch_variant=args.scratch_variant,
        pretrained_checkpoint=args.pretrained_checkpoint,
        structure_max_length=int(manifest["structure_max_length"]),
        translation_max_length=int(manifest["translation_max_length"]),
        max_new_tokens=96,
        fusion_layers=args.fusion_layers,
    ).to(device)
    trainable_parameters = [parameter for parameter in raw_model.parameters() if parameter.requires_grad]
    model: torch.nn.Module = raw_model
    if distributed:
        if is_rank0:
            print(f"Using cached DDP on {world_size} GPUs")
        model = DistributedDataParallel(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            static_graph=True,
        )
    optimizer = AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    start_step = 0
    if args.resume_from is not None:
        resume_payload = _load_checkpoint(args.resume_from, model=raw_model, optimizer=optimizer)
        start_step = _resume_step(resume_payload)
    use_autocast = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_autocast else nullcontext()

    tokenizer = raw_model.path_a.bundle.psmiles_tokenizer if raw_model.path_a is not None else None
    if tokenizer is None:
        raise RuntimeError("Expected shared Path A tokenizer to be available.")
    structure_mask_token_id = int(tokenizer.mask_token_id)
    structure_special_token_ids = {
        int(tokenizer.pad_token_id),
        int(tokenizer.cls_token_id),
        int(tokenizer.sep_token_id),
    }
    task_template = _build_task_template(
        args.batch_size,
        struct_to_prop_fraction=args.struct_to_prop_fraction,
        prop_to_struct_fraction=args.prop_to_struct_fraction,
        partial_to_struct_fraction=args.partial_to_struct_fraction,
    )

    def _make_loader(epoch_index: int) -> DataLoader:
        dataset = CachedTensorBatchDataset(
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            rank=rank,
            world_size=world_size,
            seed=args.seed + rank + epoch_index * 10_000,
            shuffle_shards=True,
            task_template=task_template,
        )
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=args.num_workers,
            prefetch_factor=4,
            persistent_workers=True,
            pin_memory=True,
        )

    current_epoch = 0
    loader = _make_loader(current_epoch)
    iterator = iter(loader)
    best_val = _existing_best_val(args.output_dir, args.resume_from)
    progress_iter = range(start_step + 1, total_steps + 1)
    progress = tqdm(progress_iter, desc=args.run_name) if is_rank0 else progress_iter

    for step in progress:
        try:
            batch = next(iterator)
        except StopIteration:
            current_epoch += 1
            loader = _make_loader(current_epoch)
            iterator = iter(loader)
            try:
                batch = next(iterator)
            except StopIteration:
                break
        batch = _move_tensor_values(
            batch,
            device,
            property_dropout=args.property_dropout,
            partial_structure_mask_probability=args.partial_structure_mask_probability,
            structure_mask_token_id=structure_mask_token_id,
            structure_special_token_ids=structure_special_token_ids,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast_context:
            outputs = model(batch)
            loss = outputs["loss"]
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
                cache_dir=args.cache_dir,
                batch_size=max(2, args.batch_size // 2),
                device=device,
                seed=args.seed + 10_000 + step,
                struct_to_prop_fraction=args.struct_to_prop_fraction,
                prop_to_struct_fraction=args.prop_to_struct_fraction,
                partial_to_struct_fraction=args.partial_to_struct_fraction,
                property_dropout=0.0,
                partial_structure_mask_probability=0.0,
                structure_mask_token_id=structure_mask_token_id,
                structure_special_token_ids=structure_special_token_ids,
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
