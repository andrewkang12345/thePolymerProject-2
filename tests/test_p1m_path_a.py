from __future__ import annotations

from importlib import import_module

import torch

from poly_any2any.data.collator import PolyAny2AnyCollator
from poly_any2any.models.model import PolyAny2AnyModel
from poly_any2any.models.tokenization import build_tokenizer
from poly_any2any.serialization.structured import parse_model_outputs
from poly_any2any.tasks import build_task_instance


def _tokenizer():
    return build_tokenizer(
        special_tokens=[
            "<TASK:PROP_TO_STRUCT>",
            "<TASK:REP_TRANSLATE>",
            "<INPUTS>",
            "<REQUESTED_OUTPUTS>",
            "<OUTPUTS>",
            "<STRUCT_PSELFIES>",
            "<STRUCT_PSMILES>",
        ]
    )


def test_p1m_path_a_keeps_rep_translate_and_trains_prop_to_struct(
    toy_polymer_examples: list[dict[str, object]],
) -> None:
    schema = import_module("poly_any2any.schema")
    polymer_example_cls = getattr(schema, "PolymerExample")
    examples = [polymer_example_cls.model_validate(example) for example in toy_polymer_examples[:2]]
    tasks = [
        build_task_instance(examples[0], task_type="REP_TRANSLATE"),
        build_task_instance(examples[1], task_type="PROP_TO_STRUCT"),
    ]
    tokenizer = _tokenizer()
    batch = PolyAny2AnyCollator(tokenizer)(tasks)
    model = PolyAny2AnyModel(
        tokenizer=tokenizer,
        family="p1m_path_a",
        backbone_name="dual_correctdeepchem_pselfies_shared",
        scratch_variant="tiny",
        structure_max_length=32,
        translation_max_length=32,
        max_new_tokens=2,
    )

    outputs = model(batch)

    assert torch.is_tensor(outputs["loss"])
    assert torch.isfinite(outputs["loss"])
    assert "rep_translate_loss" in outputs
    assert "prop_to_struct_loss" in outputs

    generated_ids = model.generate(batch)
    decoded = [tokenizer.decode(row, skip_special_tokens=True) for row in generated_ids]
    prop_to_struct_output = parse_model_outputs(decoded[1])

    assert "pselfies" in prop_to_struct_output.canonical_structure
