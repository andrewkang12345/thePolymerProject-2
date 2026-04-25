from __future__ import annotations

from importlib import import_module

import torch

from conftest import invoke_with_supported_kwargs, resolve_attr


def _resolve_collator():
    return resolve_attr(
        ["poly_any2any.data.collator", "poly_any2any.data"],
        ["PolyAny2AnyCollator", "AnyToAnyCollator", "build_collator", "create_collator"],
    )


def test_collator_builds_tensors_and_metadata(toy_polymer_examples: list[dict[str, object]]) -> None:
    schema = import_module("poly_any2any.schema")

    polymer_example_cls = getattr(schema, "PolymerExample")
    build_task = resolve_attr(
        ["poly_any2any.tasks", "poly_any2any.tasks.masking"],
        ["build_task_instance", "sample_task_instance", "make_task_instance", "build_task", "create_task_instance"],
    )
    collator_cls_or_fn = _resolve_collator()

    examples = [polymer_example_cls.model_validate(example) for example in toy_polymer_examples[:2]]
    tasks = [build_task(example, task_type="COMPLETE_MISSING") for example in examples]

    tokenizer_builder = resolve_attr(
        ["poly_any2any.models.tokenization"],
        ["build_tokenizer", "create_tokenizer", "TokenizerFactory", "TokenizerBuilder"],
    )
    tokenizer = invoke_with_supported_kwargs(
        tokenizer_builder,
        base_model_name=None,
        special_tokens=["<TASK:COMPLETE_MISSING>", "<INPUTS>", "<OUTPUTS>"],
    )

    if callable(collator_cls_or_fn) and not hasattr(collator_cls_or_fn, "__mro__"):
        collator = invoke_with_supported_kwargs(collator_cls_or_fn, tokenizer=tokenizer)
    else:
        collator = invoke_with_supported_kwargs(collator_cls_or_fn, tokenizer=tokenizer)

    batch = collator(tasks)

    assert "input_ids" in batch
    assert "attention_mask" in batch
    assert "labels" in batch
    assert isinstance(batch["input_ids"], torch.Tensor)
    assert batch["input_ids"].ndim == 2
    assert batch["labels"].shape == batch["input_ids"].shape
    assert "metadata" in batch or "task_metadata" in batch
