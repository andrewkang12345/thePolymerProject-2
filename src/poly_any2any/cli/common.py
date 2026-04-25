from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from poly_any2any.data.loaders import LOADER_REGISTRY
from poly_any2any.data.normalization.dedup import deduplicate_examples
from poly_any2any.data.normalization.models import PolymerExample
from poly_any2any.data.splits import random_split, source_aware_split, structure_group_split, time_aware_split
from poly_any2any.schema.io import read_examples_parquet, write_examples_jsonl, write_examples_parquet


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def original_cwd() -> Path:
    return repo_root()


def output_root(cfg: Any) -> Path:
    configured = None
    if cfg is not None:
        project_cfg = OmegaConf.to_container(cfg.project, resolve=True)
        if isinstance(project_cfg, dict):
            configured = project_cfg.get("output_root")
    if configured:
        path = Path(str(configured))
        return path if path.is_absolute() else repo_root() / path
    return original_cwd() / "outputs"


def data_root(cfg: Any) -> Path:
    configured = None
    if cfg is not None:
        project_cfg = OmegaConf.to_container(cfg.project, resolve=True)
        if isinstance(project_cfg, dict):
            configured = project_cfg.get("data_root")
    if configured:
        path = Path(str(configured))
        return path if path.is_absolute() else repo_root() / path
    return original_cwd() / "data"


def source_names_from_cfg(cfg: Any) -> list[str]:
    source_mix = OmegaConf.to_container(cfg.data.source_mix, resolve=True)
    return list(source_mix.keys())


def source_raw_dir(cfg: Any, source_name: str) -> Path:
    return data_root(cfg) / "raw" / source_name


def load_examples_for_source(cfg: Any, source_name: str) -> list[PolymerExample]:
    try:
        loader_cls = LOADER_REGISTRY[source_name]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset source `{source_name}`") from exc
    loader = loader_cls()
    raw_dir = source_raw_dir(cfg, source_name)
    if not raw_dir.exists() and source_name == "polyone_1m":
        raw_dir = source_raw_dir(cfg, "polyone_100m")
    fixture_filename = getattr(loader, "fixture_filename", "")
    if raw_dir.exists():
        if fixture_filename:
            if (raw_dir / fixture_filename).exists():
                return loader.load_examples(raw_dir=raw_dir)
        else:
            return loader.load_examples(raw_dir=raw_dir)
    return loader.load_examples()


def normalize_sources(cfg: Any) -> dict[str, str]:
    normalized_dir = output_root(cfg) / "normalized"
    normalized_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for source_name in source_names_from_cfg(cfg):
        examples = load_examples_for_source(cfg, source_name)
        parquet_path = normalized_dir / f"{source_name}.parquet"
        jsonl_path = normalized_dir / f"{source_name}.jsonl"
        write_examples_parquet(examples, parquet_path)
        write_examples_jsonl(examples, jsonl_path)
        results[source_name] = str(parquet_path)
    return results


def _apply_split(cfg: Any, examples: list[PolymerExample]):
    split_cfg = cfg.data.split
    val_fraction = float(split_cfg.val_fraction)
    test_fraction = float(split_cfg.test_fraction)
    train_fraction = float(split_cfg.train_fraction)
    if abs((train_fraction + val_fraction + test_fraction) - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1.0")
    strategy = str(split_cfg.strategy)
    if strategy == "source_aware":
        return source_aware_split(examples, val_fraction=val_fraction, test_fraction=test_fraction, seed=int(cfg.runtime.seed))
    if strategy == "structure_group":
        return structure_group_split(examples, val_fraction=val_fraction, test_fraction=test_fraction, seed=int(cfg.runtime.seed))
    if strategy == "time_aware":
        return time_aware_split(examples, val_fraction=val_fraction, test_fraction=test_fraction)
    return random_split(examples, val_fraction=val_fraction, test_fraction=test_fraction, seed=int(cfg.runtime.seed))


def build_mixture_artifacts(cfg: Any) -> dict[str, str]:
    normalized_paths = normalize_sources(cfg)
    all_examples: list[PolymerExample] = []
    for parquet_path in normalized_paths.values():
        all_examples.extend(read_examples_parquet(parquet_path))
    if bool(cfg.data.dedup.enabled):
        all_examples = deduplicate_examples(all_examples).unique_examples
    split_result = _apply_split(cfg, all_examples)
    for example in split_result.train:
        example.dataset_split = "train"
    for example in split_result.val:
        example.dataset_split = "val"
    for example in split_result.test:
        example.dataset_split = "test"
    mixture_examples = split_result.train + split_result.val + split_result.test
    mixture_dir = output_root(cfg) / "mixtures" / str(cfg.data.name)
    mixture_dir.mkdir(parents=True, exist_ok=True)
    mixture_path = mixture_dir / "mixture.parquet"
    write_examples_parquet(mixture_examples, mixture_path)
    manifest = {
        "mixture_name": str(cfg.data.name),
        "normalized_paths": normalized_paths,
        "num_examples": len(mixture_examples),
        "split_counts": {
            "train": len(split_result.train),
            "val": len(split_result.val),
            "test": len(split_result.test),
        },
        "mixture_path": str(mixture_path),
    }
    manifest_path = mixture_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"mixture_path": str(mixture_path), "manifest_path": str(manifest_path)}
