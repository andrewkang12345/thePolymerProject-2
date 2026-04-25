from __future__ import annotations

from importlib import import_module

import torch

from conftest import call_with_batch, invoke_with_supported_kwargs, resolve_attr


def _resolve_model_builder():
    return resolve_attr(
        ["poly_any2any.models.model", "poly_any2any.models.enc_dec"],
        ["PolyAny2AnyModel", "AnyToAnyModel", "build_model", "PolyAny2AnyEncoderDecoder"],
    )


def test_model_forward_and_generate_smoke(toy_polymer_examples: list[dict[str, object]]) -> None:
    schema = import_module("poly_any2any.schema")

    polymer_example_cls = getattr(schema, "PolymerExample")
    build_task = resolve_attr(
        ["poly_any2any.tasks", "poly_any2any.tasks.masking"],
        ["build_task_instance", "sample_task_instance", "make_task_instance", "build_task", "create_task_instance"],
    )
    collator_cls = resolve_attr(
        ["poly_any2any.data.collator", "poly_any2any.data"],
        ["PolyAny2AnyCollator", "AnyToAnyCollator", "build_collator", "create_collator"],
    )
    tokenizer_builder = resolve_attr(
        ["poly_any2any.models.tokenization"],
        ["build_tokenizer", "create_tokenizer", "TokenizerFactory", "TokenizerBuilder"],
    )
    model_builder = _resolve_model_builder()

    tokenizer = invoke_with_supported_kwargs(
        tokenizer_builder,
        base_model_name=None,
        special_tokens=["<TASK:COMPLETE_MISSING>", "<INPUTS>", "<OUTPUTS>"],
    )
    collator = invoke_with_supported_kwargs(collator_cls, tokenizer=tokenizer)
    examples = [polymer_example_cls.model_validate(example) for example in toy_polymer_examples[:2]]
    tasks = [build_task(example, task_type="COMPLETE_MISSING") for example in examples]
    batch = collator(tasks)

    if hasattr(model_builder, "from_config"):
        model = model_builder.from_config({"backbone_name": "t5-small", "canonical_target": "pselfies", "tokenizer": tokenizer})
    elif isinstance(model_builder, type):
        model = invoke_with_supported_kwargs(model_builder, backbone_name="t5-small", canonical_target="pselfies", tokenizer=tokenizer)
    else:
        model = invoke_with_supported_kwargs(model_builder, backbone_name="t5-small", canonical_target="pselfies", tokenizer=tokenizer)

    model.eval()
    with torch.no_grad():
        forward_out = call_with_batch(model, batch)

    if isinstance(forward_out, dict):
        assert "loss" in forward_out
        loss = forward_out["loss"]
    else:
        assert hasattr(forward_out, "loss")
        loss = forward_out.loss
    assert torch.is_tensor(loss)
    assert loss.ndim == 0

    if hasattr(model, "generate"):
        with torch.no_grad():
            generated = call_with_batch(model.generate, batch)
        assert generated is not None
