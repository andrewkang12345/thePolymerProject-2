from __future__ import annotations

from typing import Any

import torch

from poly_any2any.data.normalization.models import TaskInstance
from poly_any2any.serialization.structured import serialize_inputs, serialize_targets


class PolyAny2AnyCollator:
    def __init__(self, tokenizer: Any, max_length: int | None = None, max_target_length: int | None = None) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_target_length = max_target_length

    def __call__(self, batch: list[TaskInstance]) -> dict[str, Any]:
        input_texts = [serialize_inputs(item) for item in batch]
        target_texts = [serialize_targets(item.decoding_target) for item in batch]
        input_encoded = self.tokenizer.batch_encode(input_texts)
        target_encoded = self.tokenizer.batch_encode(target_texts)
        common_length = max(input_encoded["input_ids"].shape[1], target_encoded["input_ids"].shape[1])
        if input_encoded["input_ids"].shape[1] != common_length:
            input_encoded = self.tokenizer.batch_encode(input_texts, pad_to_length=common_length)
        if target_encoded["input_ids"].shape[1] != common_length:
            target_encoded = self.tokenizer.batch_encode(target_texts, pad_to_length=common_length)
        labels = target_encoded["input_ids"].clone()
        labels[target_encoded["attention_mask"] == 0] = -100
        return {
            "input_ids": input_encoded["input_ids"],
            "attention_mask": input_encoded["attention_mask"],
            "labels": labels,
            "decoder_attention_mask": target_encoded["attention_mask"],
            "metadata": [item.metadata for item in batch],
            "input_texts": input_texts,
            "target_texts": target_texts,
            "task_instances": batch,
        }


def build_collator(tokenizer: Any, **kwargs: Any) -> PolyAny2AnyCollator:
    return PolyAny2AnyCollator(tokenizer=tokenizer, **kwargs)
