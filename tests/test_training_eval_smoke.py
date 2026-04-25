from __future__ import annotations

from importlib import import_module

from conftest import invoke_with_supported_kwargs, resolve_attr


def _resolve_train_runner():
    for module_name in ["poly_any2any.training", "poly_any2any.training.train"]:
        try:
            module = import_module(module_name)
        except Exception:
            continue
        for attr_name in ["train_one_epoch", "run_training", "fit", "train_model"]:
            if hasattr(module, attr_name):
                return getattr(module, attr_name)
    return None


def _resolve_eval_runner():
    for module_name in ["poly_any2any.evaluation", "poly_any2any.evaluation.evaluate"]:
        try:
            module = import_module(module_name)
        except Exception:
            continue
        for attr_name in ["evaluate", "run_evaluation", "evaluate_model"]:
            if hasattr(module, attr_name):
                return getattr(module, attr_name)
    return None


def test_toy_training_and_evaluation_smoke(toy_polymer_examples: list[dict[str, object]]) -> None:
    schema = import_module("poly_any2any.schema")

    polymer_example_cls = getattr(schema, "PolymerExample")
    build_task = resolve_attr(
        ["poly_any2any.tasks", "poly_any2any.tasks.masking"],
        ["build_task_instance", "sample_task_instance", "make_task_instance", "build_task", "create_task_instance"],
    )
    tokenizer_builder = resolve_attr(
        ["poly_any2any.models.tokenization"],
        ["build_tokenizer", "create_tokenizer", "TokenizerFactory", "TokenizerBuilder"],
    )
    collator_cls = resolve_attr(
        ["poly_any2any.data.collator", "poly_any2any.data"],
        ["PolyAny2AnyCollator", "AnyToAnyCollator", "build_collator", "create_collator"],
    )
    model_builder = resolve_attr(
        ["poly_any2any.models.model", "poly_any2any.models.enc_dec"],
        ["PolyAny2AnyModel", "AnyToAnyModel", "build_model", "PolyAny2AnyEncoderDecoder"],
    )

    tokenizer = invoke_with_supported_kwargs(
        tokenizer_builder,
        base_model_name=None,
        special_tokens=["<TASK:COMPLETE_MISSING>", "<INPUTS>", "<OUTPUTS>"],
    )
    collator = invoke_with_supported_kwargs(collator_cls, tokenizer=tokenizer)
    examples = [polymer_example_cls.model_validate(example) for example in toy_polymer_examples[:3]]
    tasks = [build_task(example, task_type="COMPLETE_MISSING") for example in examples]
    batch = collator(tasks)

    if hasattr(model_builder, "from_config"):
        model = model_builder.from_config({"backbone_name": "t5-small", "canonical_target": "pselfies", "tokenizer": tokenizer})
    elif isinstance(model_builder, type):
        model = model_builder(backbone_name="t5-small", canonical_target="pselfies", tokenizer=tokenizer)
    else:
        model = model_builder(backbone_name="t5-small", canonical_target="pselfies", tokenizer=tokenizer)

    train_runner = _resolve_train_runner()
    eval_runner = _resolve_eval_runner()
    assert train_runner is not None, "Expected a train runner in poly_any2any.training"
    assert eval_runner is not None, "Expected an eval runner in poly_any2any.evaluation"

    train_result = invoke_with_supported_kwargs(
        train_runner,
        model=model,
        batch=batch,
        tokenizer=tokenizer,
        collator=collator,
        max_steps=1,
        num_steps=1,
        steps=1,
    )
    assert train_result is not None

    eval_result = invoke_with_supported_kwargs(
        eval_runner,
        model=model,
        batch=batch,
        tokenizer=tokenizer,
        collator=collator,
    )
    assert eval_result is not None
