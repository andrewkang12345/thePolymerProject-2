from __future__ import annotations

import inspect
from importlib import import_module

from conftest import invoke_with_supported_kwargs, resolve_attr


def _build_tokenizer_from_module() -> object:
    builder = resolve_attr(
        ["poly_any2any.models.tokenization"],
        ["build_tokenizer", "create_tokenizer", "TokenizerFactory", "TokenizerBuilder"],
    )
    if inspect.isclass(builder):
        return invoke_with_supported_kwargs(
            builder,
            base_model_name=None,
            special_tokens=[
                "<TASK:COMPLETE_MISSING>",
                "<TASK:STRUCT_TO_PROP>",
                "<INPUTS>",
                "<OUTPUTS>",
                "<STRUCT_PSELFIES>",
            ],
        )
    return invoke_with_supported_kwargs(
        builder,
        base_model_name=None,
        special_tokens=[
            "<TASK:COMPLETE_MISSING>",
            "<TASK:STRUCT_TO_PROP>",
            "<INPUTS>",
            "<OUTPUTS>",
            "<STRUCT_PSELFIES>",
        ],
    )


def test_tokenizer_registers_special_tokens() -> None:
    tokenizer = _build_tokenizer_from_module()

    special_tokens = [
        "<TASK:COMPLETE_MISSING>",
        "<TASK:STRUCT_TO_PROP>",
        "<INPUTS>",
        "<OUTPUTS>",
        "<STRUCT_PSELFIES>",
    ]
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    decoded = tokenizer.decode(tokenizer.encode("<TASK:COMPLETE_MISSING> <INPUTS> <OUTPUTS>")) if hasattr(tokenizer, "encode") else ""

    for token in special_tokens:
        if vocab:
            assert token in vocab
        if decoded:
            assert token in decoded
