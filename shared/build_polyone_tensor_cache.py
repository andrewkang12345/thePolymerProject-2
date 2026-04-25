#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SHARED = ROOT / "shared"
for path in (SRC, SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from poly_any2any.data.loaders.polyone import PolyOne100MLoader
from poly_any2any.models.model import _import_p1m, _property_name, _scaled_numeric, _slot_value, _stable_bucket


def _property_features(slot: Any) -> list[float]:
    numeric = _slot_value(slot)
    text_value = getattr(slot, "categorical_value", None)
    if text_value is None:
        text_value = getattr(slot, "value", None)
    categorical_bucket = 0.0
    if numeric is None and text_value not in {None, "MISSING"}:
        categorical_bucket = _stable_bucket(str(text_value), 997) / 996.0
    return [
        _scaled_numeric(numeric),
        1.0 if numeric is not None else 0.0,
        categorical_bucket,
        1.0 if text_value in {None, "MISSING"} else 0.0,
    ]


def _encode(tokenizer: Any, text: str, max_length: int) -> tuple[list[int], list[int]]:
    ids = tokenizer.encode(text, add_special_tokens=True, max_length=max_length)[:max_length]
    pad_id = int(tokenizer.pad_token_id)
    mask = [1] * len(ids)
    if len(ids) < max_length:
        ids = ids + [pad_id] * (max_length - len(ids))
        mask = mask + [0] * (max_length - len(mask))
    return ids, mask


def _flush(
    *,
    output_dir: Path,
    shard_index: int,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, torch.Tensor] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key == "property_features":
            payload[key] = torch.tensor(values, dtype=torch.float16)
        elif key == "property_values":
            payload[key] = torch.tensor(values, dtype=torch.float32)
        elif key in {"structure_attention_mask", "property_mask", "target_attention_mask"}:
            payload[key] = torch.tensor(values, dtype=torch.uint8)
        else:
            payload[key] = torch.tensor(values, dtype=torch.int32)
    torch.save(payload, output_dir / f"shard_{shard_index:05d}.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--polyone-root", type=Path, default=ROOT / "data" / "raw" / "polyone_100m")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "shared" / "cache" / "polyone5m_tensor_v1")
    parser.add_argument("--max-records", type=int, default=5_000_000)
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--structure-max-length", type=int, default=192)
    parser.add_argument("--translation-max-length", type=int, default=160)
    parser.add_argument("--max-properties", type=int, default=48)
    parser.add_argument("--property-hash-buckets", type=int, default=2048)
    from poly_any2any.utils import p1m_src_path
    parser.add_argument("--p1m-src", default=str(p1m_src_path()))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    (
        DualTokenizerBundle,
        _ContinuationModel,
        _masked_mean,
        psmiles_language_id,
        pselfies_language_id,
    ) = _import_p1m(args.p1m_src)
    bundle = DualTokenizerBundle.load(
        max_len=max(args.structure_max_length, args.translation_max_length),
        use_original_deepchem=True,
    )
    loader = PolyOne100MLoader()
    rows: list[dict[str, Any]] = []
    written = 0
    shard_index = 0
    progress = tqdm(total=args.max_records, desc="build_polyone_tensor_cache")
    for raw_record in loader.iter_raw_records(args.polyone_root):
        if written >= args.max_records:
            break
        try:
            example = loader.normalize_record(raw_record)
        except Exception:
            continue
        if not example.structure.psmiles or not example.structure.pselfies or not example.properties:
            continue
        structure_ids, structure_mask = _encode(
            bundle.psmiles_tokenizer,
            example.structure.psmiles,
            args.structure_max_length,
        )
        target_ids, target_mask = _encode(
            bundle.pselfies_tokenizer,
            example.structure.pselfies,
            args.translation_max_length,
        )
        property_name_ids = [0] * args.max_properties
        property_features = [[0.0, 0.0, 0.0, 1.0] for _ in range(args.max_properties)]
        property_values = [0.0] * args.max_properties
        property_mask = [0] * args.max_properties
        for index, slot in enumerate(example.properties[: args.max_properties]):
            property_name_ids[index] = _stable_bucket(_property_name(slot), args.property_hash_buckets)
            property_features[index] = _property_features(slot)
            value = _slot_value(slot)
            property_values[index] = _scaled_numeric(value) if value is not None and math.isfinite(value) else 0.0
            property_mask[index] = 1 if value is not None else 0
        if not any(property_mask):
            continue
        rows.append(
            {
                "structure_input_ids": structure_ids,
                "structure_attention_mask": structure_mask,
                "structure_language_ids": psmiles_language_id,
                "target_ids": target_ids,
                "target_attention_mask": target_mask,
                "target_language_ids": pselfies_language_id,
                "property_name_ids": property_name_ids,
                "property_features": property_features,
                "property_values": property_values,
                "property_mask": property_mask,
            }
        )
        written += 1
        progress.update(1)
        if len(rows) >= args.shard_size:
            _flush(output_dir=args.output_dir, shard_index=shard_index, rows=rows)
            shard_index += 1
            rows = []
    _flush(output_dir=args.output_dir, shard_index=shard_index, rows=rows)
    progress.close()
    manifest = {
        "num_records": written,
        "shard_size": args.shard_size,
        "num_shards": shard_index + (1 if rows else 0),
        "structure_max_length": args.structure_max_length,
        "translation_max_length": args.translation_max_length,
        "max_properties": args.max_properties,
        "property_hash_buckets": args.property_hash_buckets,
        "source": str(args.polyone_root),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
