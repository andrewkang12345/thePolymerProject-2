#!/usr/bin/env python3
"""Cross-task consistency ablation with T5-style [At]-anchored generation.

Single ablation (D): supervised multitask + gen2pred + pred2gen + T5-anchored
PROP_TO_STRUCT where attachment tokens [At] are given as anchors in the input
and the model fills spans around them (like T5 span infilling).
"""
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
from poly_any2any.utils import p1m_src_path, seed_everything
from shared_model import SharedPolyAny2AnyModel
from shared_model_crosstask import CrossTaskSharedAdapter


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
    gen2pred_weight: float
    pred2gen_weight: float
    consistency_every_n_steps: int
    consistency_subsample: int
    num_shards: int | None
    distributed: bool
    world_size: int


# ---------------------------------------------------------------
# T5-style [At]-anchored span masking for PROP_TO_STRUCT
# ---------------------------------------------------------------
# Given a pSELFIES sequence like:
#   [CLS] [C] [N] ... [At] ... [At] ... [SEP]
# We produce:
#   encoder input:  [CLS] <extra_id_0> [At] <extra_id_1> [At] <extra_id_2> [SEP]
#   decoder target: <extra_id_0> span0_tokens <extra_id_1> span1_tokens <extra_id_2> span2_tokens [SEP]
#
# The [At] tokens are always visible as anchors.  The model learns to
# generate the polymer content around them, exactly like T5 infilling.


AT_TOKEN_ID = 81       # [At] in pSELFIES vocab
EXTRA_ID_0 = 147       # <extra_id_0> = first sentinel
CLS_ID = 1
SEP_ID = 2
PAD_ID = 0


def _t5_anchor_single(
    target_ids: torch.Tensor,
    target_attn: torch.Tensor,
    max_input_len: int,
    max_target_len: int,
    noise_density: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform one pSELFIES sequence into T5-anchored input/target pair.

    Matches pretraining span_infilling convention: splits sequence into regions
    at every [At] token (not just first/last), then masks each region independently
    with `noise_density` probability. [At] tokens are always preserved as anchors.

    With noise_density=1.0, all regions are masked (maximum corruption — useful for
    PROP_TO_STRUCT where we want the model to generate the full structure from
    properties alone).  With noise_density=0.15, only ~15% of regions are masked
    (matches pretraining).

    Returns: (new_input_ids, new_input_attn, new_target_ids, new_target_attn)
    """
    rng = rng or random
    ids = target_ids.tolist()
    valid_len = int(target_attn.sum().item())
    ids = ids[:valid_len]

    # Strip CLS/SEP wrappers to get bare content
    content = ids[:]
    if content and content[0] == CLS_ID:
        content = content[1:]
    if content and content[-1] == SEP_ID:
        content = content[:-1]

    # Split into regions separated by [At] tokens
    regions: list[list[int]] = [[]]
    for tok in content:
        if tok == AT_TOKEN_ID:
            regions.append([])
        else:
            regions[-1].append(tok)
    num_attachments = len(regions) - 1

    # Decide which regions to mask (independent Bernoulli w/ noise_density)
    mask_flags = [rng.random() < noise_density for _ in regions]
    if not any(mask_flags):
        # Fallback: guarantee at least one masked region
        non_empty = [i for i, r in enumerate(regions) if r] or list(range(len(regions)))
        if non_empty:
            mask_flags[rng.choice(non_empty)] = True

    # Build encoder input and decoder target
    inp: list[int] = [CLS_ID]
    tgt: list[int] = []
    sentinel_idx = 0
    max_sentinels = 100
    for r_idx, region in enumerate(regions):
        if mask_flags[r_idx] and sentinel_idx < max_sentinels:
            sentinel = EXTRA_ID_0 + sentinel_idx
            sentinel_idx += 1
            inp.append(sentinel)
            tgt.append(sentinel)
            tgt.extend(region)
        else:
            inp.extend(region)
        # Put the attachment token (anchor) back between regions
        if r_idx < num_attachments:
            inp.append(AT_TOKEN_ID)
    # Closing sentinel in target marks end
    if sentinel_idx < max_sentinels:
        tgt.append(EXTRA_ID_0 + sentinel_idx)
    inp.append(SEP_ID)
    tgt.append(SEP_ID)

    # Pad to max lengths
    def _pad(seq: list[int], max_len: int) -> tuple[list[int], list[int]]:
        seq = seq[:max_len]
        attn = [1] * len(seq)
        pad_len = max_len - len(seq)
        return seq + [PAD_ID] * pad_len, attn + [0] * pad_len

    inp_ids, inp_attn = _pad(inp, max_input_len)
    tgt_ids, tgt_attn = _pad(tgt, max_target_len)
    return (
        torch.tensor(inp_ids, dtype=torch.long),
        torch.tensor(inp_attn, dtype=torch.long),
        torch.tensor(tgt_ids, dtype=torch.long),
        torch.tensor(tgt_attn, dtype=torch.long),
    )


def _apply_t5_anchoring(
    batch: dict[str, Any],
    max_structure_len: int,
    max_target_len: int,
    partial_noise_density: float = 0.15,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Apply T5-style [At]-anchored span masking to PROP_TO_STRUCT and
    PARTIAL_TO_STRUCT rows.

    - PROP_TO_STRUCT:    noise_density=1.0 (mask all regions). Model must
      generate the whole structure from properties + [At] anchors alone.
      Encoder input becomes [CLS] <s0> [At] <s1> [At] <s2> [SEP].
    - PARTIAL_TO_STRUCT: noise_density=partial_noise_density (default 0.15).
      Standard T5 span MLM — each region between [At]s is independently
      masked with this probability; unmasked regions stay visible.
      Encoder input is a mix of real content and sentinel tokens with
      [At] always preserved.

    In both cases the decoder target is the sentinel-framed spans the
    model must predict. All rows are retagged task_kind=PARTIAL_TO_STRUCT
    so the encoder sees the structure + property tokens together.
    """
    task_kind = batch["task_kind"].long()
    prop_mask = task_kind.eq(PROP_TO_STRUCT)
    partial_mask = task_kind.eq(PARTIAL_TO_STRUCT)
    affected = prop_mask | partial_mask
    if not affected.any():
        return batch

    batch = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
    affected_indices = affected.nonzero(as_tuple=True)[0]

    sampler = rng or random
    for idx in affected_indices:
        i = idx.item()
        kind = int(task_kind[i])
        if kind == PROP_TO_STRUCT:
            # Sample noise_density uniformly in [0.7, 1.0].
            # Usually masks all 3 regions (matches inference where all are masked)
            # but sometimes reveals one, so the model can't collapse to
            # "dump everything in span0" when all regions happen to be masked.
            noise = 0.7 + 0.3 * sampler.random()
        else:
            noise = partial_noise_density
        new_inp, new_inp_attn, new_tgt, new_tgt_attn = _t5_anchor_single(
            batch["target_ids"][i],
            batch["target_attention_mask"][i] if "target_attention_mask" in batch
            else (batch["target_ids"][i] != PAD_ID).long(),
            max_structure_len,
            max_target_len,
            noise_density=noise,
            rng=rng,
        )
        device = batch["structure_input_ids"].device
        batch["structure_input_ids"][i, :max_structure_len] = new_inp.to(device)
        batch["structure_attention_mask"][i, :max_structure_len] = new_inp_attn.to(device)
        batch["structure_language_ids"][i] = 1  # pselfies_language_id
        batch["target_ids"][i, :max_target_len] = new_tgt.to(device)
        if "target_attention_mask" in batch:
            batch["target_attention_mask"][i, :max_target_len] = new_tgt_attn.to(device)
        # Use PARTIAL_TO_STRUCT so the encoder sees both structure + properties
        batch["task_kind"][i] = PARTIAL_TO_STRUCT
        batch["task_ids"][i] = PARTIAL_TO_STRUCT

    return batch


class CachedTensorBatchDataset(IterableDataset):
    """Reads pre-built tensor shards with optional shard count limit."""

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
        max_shards: int | None = None,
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
        if max_shards is not None:
            self.shards = self.shards[:max_shards]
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
        local_shards = [
            s for i, s in enumerate(shards) if i % self.world_size == self.rank
        ]
        local_shards = [
            s for i, s in enumerate(local_shards) if i % num_workers == worker_id
        ]
        for shard in local_shards:
            payload = torch.load(shard, map_location="cpu", weights_only=False)
            size = int(payload["structure_input_ids"].shape[0])
            order = torch.randperm(
                size, generator=torch.Generator().manual_seed(rng.randrange(2**31))
            )
            for start in range(0, size - self.batch_size + 1, self.batch_size):
                indices = order[start : start + self.batch_size]
                batch = {
                    k: v.index_select(0, indices) for k, v in payload.items()
                }
                task_kind = self.task_template.index_select(
                    0,
                    torch.randperm(
                        self.batch_size,
                        generator=torch.Generator().manual_seed(
                            rng.randrange(2**31)
                        ),
                    ),
                )
                batch["task_kind"] = task_kind
                batch["task_ids"] = task_kind.clone()
                batch["cached_tensor_batch"] = torch.ones(1, dtype=torch.uint8)
                yield batch
            del payload


def _weighted_counts(batch_size: int, fractions: list[float]) -> list[int]:
    total = sum(max(v, 0.0) for v in fractions)
    if total <= 0:
        raise ValueError("Task fractions must sum to a positive value.")
    normalized = [max(v, 0.0) / total for v in fractions]
    counts = [int(math.floor(batch_size * v)) for v in normalized]
    remainder = batch_size - sum(counts)
    if remainder > 0:
        remainders = sorted(
            (((batch_size * v) - c, i)
             for i, (v, c) in enumerate(zip(normalized, counts, strict=True))),
            reverse=True,
        )
        for _frac, idx in remainders[:remainder]:
            counts[idx] += 1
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
    return (
        [STRUCT_TO_PROP] * counts[0]
        + [PROP_TO_STRUCT] * counts[1]
        + [PARTIAL_TO_STRUCT] * counts[2]
    )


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
        moved[key] = (
            value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        )
    property_mask = moved["property_mask"].bool()
    task_kind = moved["task_kind"].long()
    prop_task = (
        task_kind.eq(PROP_TO_STRUCT) | task_kind.eq(PARTIAL_TO_STRUCT)
    ).unsqueeze(1)
    moved["property_dropout_mask"] = (
        torch.rand(property_mask.shape, device=device).lt(property_dropout)
        & property_mask
        & prop_task
    )
    # NOTE: BERT-style per-token masking is intentionally disabled.
    # T5-style span masking is applied upstream in _apply_t5_anchoring instead,
    # matching the pretraining objective. partial_structure_mask_probability
    # now flows to _t5_anchor_single as the per-region Bernoulli rate.
    return moved


def _metrics_from_outputs(outputs: dict[str, torch.Tensor]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in outputs.items():
        if torch.is_tensor(value) and value.numel() == 1:
            metrics[key] = float(value.detach().cpu())
    return metrics


def evaluate(
    *,
    model: Any,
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
    max_shards: int | None = None,
    max_structure_len: int = 192,
    max_target_len: int = 160,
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
        max_shards=max_shards,
    )
    loader = DataLoader(
        dataset, batch_size=None, num_workers=2, prefetch_factor=2,
        persistent_workers=True, pin_memory=True,
    )
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            # Apply T5 anchoring before moving to device
            batch = _apply_t5_anchoring(batch, max_structure_len, max_target_len, partial_noise_density=partial_structure_mask_probability)
            batch = _move_tensor_values(
                batch, device,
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
    path: Path, *, model: Any, optimizer: AdamW,
    config: TrainConfig, metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }, path)


def parse_args() -> argparse.Namespace:
    from poly_any2any.utils import p1m_root_path
    default_p1m = p1m_root_path()
    parser = argparse.ArgumentParser(
        description="Cross-task ablation D: gen2pred + pred2gen + T5-anchored generation"
    )
    parser.add_argument("--run-name", default="crosstask_t5anchor_D")
    parser.add_argument(
        "--cache-dir", type=Path,
        default=ROOT / "shared" / "cache" / "polyone5m_tensor_v1",
    )
    parser.add_argument(
        "--pretrained-checkpoint", type=Path,
        default=default_p1m / "outputs"
        / "polyone1m_dual_correctdeepchem_deep_selfiesmlm_vw1_tw1" / "latest.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scratch-variant", default="deep")
    parser.add_argument("--fusion-layers", type=int, default=2)
    parser.add_argument("--property-dropout", type=float, default=0.15)
    parser.add_argument("--partial-structure-mask-probability", type=float, default=0.15)
    parser.add_argument("--struct-to-prop-fraction", type=float, default=0.50)
    parser.add_argument("--prop-to-struct-fraction", type=float, default=0.25)
    parser.add_argument("--partial-to-struct-fraction", type=float, default=0.25)
    parser.add_argument("--gen2pred-weight", type=float, default=0.1)
    parser.add_argument("--pred2gen-weight", type=float, default=0.1)
    parser.add_argument("--consistency-every-n-steps", type=int, default=4)
    parser.add_argument("--consistency-subsample", type=int, default=4)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--wandb-project", default="poly-any2any-ablation")
    parser.add_argument("--wandb-mode", default="offline")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = ROOT / "shared" / "outputs" / "ablation_crosstask" / "D"
    return args


class _AdapterWrapper(torch.nn.Module):
    """Thin wrapper so CrossTaskSharedAdapter works like SharedPolyAny2AnyModel."""

    def __init__(self, adapter: CrossTaskSharedAdapter, tokenizer: Any) -> None:
        super().__init__()
        self.path_a = adapter
        self.tokenizer = tokenizer

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if "cached_tensor_batch" in batch:
            return self.path_a.forward_cached_tensors(batch)
        return self.path_a(batch)


def main() -> int:
    args = parse_args()
    distributed, rank, local_rank, world_size = _distributed_context()
    is_rank0 = rank == 0
    seed_everything(args.seed + rank)

    manifest = json.loads(
        (args.cache_dir / "manifest.json").read_text(encoding="utf-8")
    )
    max_structure_len = int(manifest["structure_max_length"])
    max_target_len = int(manifest["translation_max_length"])

    config = TrainConfig(
        run_name=args.run_name,
        cache_dir=str(args.cache_dir),
        pretrained_checkpoint=str(args.pretrained_checkpoint),
        resume_from=str(args.resume_from) if args.resume_from else None,
        output_dir=str(args.output_dir),
        batch_size=args.batch_size,
        steps=args.steps,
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
        gen2pred_weight=args.gen2pred_weight,
        pred2gen_weight=args.pred2gen_weight,
        consistency_every_n_steps=args.consistency_every_n_steps,
        consistency_subsample=args.consistency_subsample,
        num_shards=args.num_shards,
        distributed=distributed,
        world_size=world_size,
    )

    if is_rank0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "config.json").write_text(
            json.dumps(asdict(config), indent=2), encoding="utf-8"
        )

    # Wandb
    wandb = None
    if is_rank0:
        try:
            import wandb
        except Exception:
            wandb = None
    run = None
    if is_rank0 and wandb is not None:
        run = wandb.init(
            project=args.wandb_project, name=args.run_name,
            mode=args.wandb_mode, dir=str(args.output_dir),
            config=asdict(config), reinit="finish_previous",
        )

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    tokenizer = build_tokenizer(special_tokens=SPECIAL_TOKENS)

    # Build model: ablation D = gen2pred + pred2gen, no validity constraints
    adapter = CrossTaskSharedAdapter(
        enable_gen2pred=True,
        enable_pred2gen=True,
        enable_validity_constraints=False,
        gen2pred_weight=args.gen2pred_weight,
        pred2gen_weight=args.pred2gen_weight,
        consistency_subsample=args.consistency_subsample,
        p1m_src=str(p1m_src_path()),
        pretrained_checkpoint=str(args.pretrained_checkpoint),
        backbone_name="dual_correctdeepchem_pselfies_shared",
        scratch_variant=args.scratch_variant,
        structure_max_length=max_structure_len,
        translation_max_length=max_target_len,
        max_new_tokens=96,
        property_hash_buckets=int(manifest.get("property_hash_buckets", 2048)),
        dropout=0.1,
        fusion_layers=args.fusion_layers,
    )
    raw_model = _AdapterWrapper(adapter, tokenizer).to(device)

    trainable_parameters = [p for p in raw_model.parameters() if p.requires_grad]
    if is_rank0:
        total_params = sum(p.numel() for p in trainable_parameters)
        print(f"Ablation D (T5-anchored): {total_params:,} trainable params")
        print(f"  gen2pred=True, pred2gen=True, t5_anchor=True")

    model: torch.nn.Module = raw_model
    if distributed:
        model = DistributedDataParallel(
            raw_model, device_ids=[local_rank], output_device=local_rank,
            find_unused_parameters=True, gradient_as_bucket_view=True,
        )

    optimizer = AdamW(
        trainable_parameters, lr=args.learning_rate, weight_decay=args.weight_decay
    )

    start_step = 0
    if args.resume_from is not None:
        payload = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(payload["model_state_dict"], strict=False)
        if "optimizer_state_dict" in payload:
            try:
                optimizer.load_state_dict(payload["optimizer_state_dict"])
            except Exception:
                pass
        metrics = payload.get("metrics", {})
        if isinstance(metrics, dict) and metrics.get("step") is not None:
            start_step = int(metrics["step"])

    # Autocast: V100 = fp16, A100/H100 = bf16
    use_autocast = device.type == "cuda"
    if use_autocast:
        autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_context = torch.autocast(device_type="cuda", dtype=autocast_dtype)
    else:
        autocast_context = nullcontext()

    tok = raw_model.path_a.bundle.psmiles_tokenizer
    structure_mask_token_id = int(tok.mask_token_id)
    structure_special_token_ids = {
        int(tok.pad_token_id), int(tok.cls_token_id), int(tok.sep_token_id),
    }

    task_template = _build_task_template(
        args.batch_size,
        struct_to_prop_fraction=args.struct_to_prop_fraction,
        prop_to_struct_fraction=args.prop_to_struct_fraction,
        partial_to_struct_fraction=args.partial_to_struct_fraction,
    )

    def _make_loader(epoch_index: int) -> DataLoader:
        dataset = CachedTensorBatchDataset(
            cache_dir=args.cache_dir, batch_size=args.batch_size,
            rank=rank, world_size=world_size,
            seed=args.seed + rank + epoch_index * 10_000,
            shuffle_shards=True, task_template=task_template,
            max_shards=args.num_shards,
        )
        return DataLoader(
            dataset, batch_size=None, num_workers=args.num_workers,
            prefetch_factor=4, persistent_workers=True, pin_memory=True,
        )

    current_epoch = 0
    loader = _make_loader(current_epoch)
    iterator = iter(loader)
    best_val = math.inf
    progress_iter = range(start_step + 1, args.steps + 1)
    progress = tqdm(progress_iter, desc=args.run_name) if is_rank0 else progress_iter
    use_scaler = use_autocast and autocast_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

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

        # Apply T5 anchoring to PROP_TO_STRUCT rows BEFORE moving to GPU
        batch = _apply_t5_anchoring(batch, max_structure_len, max_target_len, partial_noise_density=args.partial_structure_mask_probability)

        batch = _move_tensor_values(
            batch, device,
            property_dropout=args.property_dropout,
            partial_structure_mask_probability=args.partial_structure_mask_probability,
            structure_mask_token_id=structure_mask_token_id,
            structure_special_token_ids=structure_special_token_ids,
        )

        # Toggle consistency losses
        do_consistency = step % args.consistency_every_n_steps == 0
        raw_model.path_a.enable_gen2pred = do_consistency
        raw_model.path_a.enable_pred2gen = do_consistency

        model.train()
        optimizer.zero_grad(set_to_none=True)

        with autocast_context:
            outputs = model(batch)
            loss = outputs["loss"]

        if scaler is not None:
            scaler.scale(loss).backward()
            if args.gradient_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_parameters, args.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, args.gradient_clip_norm)
            optimizer.step()

        train_metrics = {
            f"train/{k}": v for k, v in _metrics_from_outputs(outputs).items()
        }
        train_metrics["step"] = step
        if is_rank0:
            loss_str = f"{train_metrics.get('train/loss', float('nan')):.3f}"
            extra = ""
            if "train/gen2pred_loss" in train_metrics:
                extra += f" g2p={train_metrics['train/gen2pred_loss']:.3f}"
            if "train/pred2gen_loss" in train_metrics:
                extra += f" p2g={train_metrics['train/pred2gen_loss']:.3f}"
            progress.set_postfix_str(f"loss={loss_str}{extra}")
        if is_rank0 and run is not None and (step == 1 or step % 25 == 0):
            run.log(train_metrics, step=step)

        should_eval = step % args.eval_every == 0 or step == args.steps
        should_save = step % args.save_every == 0 or step == args.steps
        if is_rank0 and should_eval:
            raw_model.path_a.enable_gen2pred = False
            raw_model.path_a.enable_pred2gen = False
            val_metrics = evaluate(
                model=raw_model, cache_dir=args.cache_dir,
                batch_size=max(2, args.batch_size // 2),
                device=device, seed=args.seed + 10_000 + step,
                struct_to_prop_fraction=args.struct_to_prop_fraction,
                prop_to_struct_fraction=args.prop_to_struct_fraction,
                partial_to_struct_fraction=args.partial_to_struct_fraction,
                property_dropout=0.0, partial_structure_mask_probability=0.0,
                structure_mask_token_id=structure_mask_token_id,
                structure_special_token_ids=structure_special_token_ids,
                max_shards=args.num_shards,
                max_structure_len=max_structure_len,
                max_target_len=max_target_len,
            )
            val_metrics["step"] = step
            if run is not None:
                run.log(val_metrics, step=step)
            current_val = val_metrics.get("val/loss", math.inf)
            if is_rank0:
                print(f"  [eval step {step}] val/loss={current_val:.4f}"
                      + (f" (new best)" if current_val < best_val else ""))
            if current_val < best_val:
                best_val = current_val
                _save_checkpoint(
                    args.output_dir / "best.pt", model=raw_model,
                    optimizer=optimizer, config=config, metrics=val_metrics,
                )
        if is_rank0 and should_save:
            _save_checkpoint(
                args.output_dir / "latest.pt", model=raw_model,
                optimizer=optimizer, config=config,
                metrics={"step": step, **train_metrics},
            )
        if distributed and (should_eval or should_save):
            dist.barrier()

    if run is not None:
        run.finish()
    _cleanup_distributed(distributed)
    return 0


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


if __name__ == "__main__":
    raise SystemExit(main())
