"""Repository-level pytest helpers.

This mirrors the helpers used by the fixture-backed tests so direct imports
like `from conftest import ...` resolve under plain `pytest` invocation.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import pytest


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

FIXTURE_DIR = ROOT / "tests" / "fixtures"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def resolve_attr(module_names: Iterable[str], attr_names: Iterable[str]) -> Any:
    from importlib import import_module

    last_error: Exception | None = None
    for module_name in module_names:
        try:
            module = import_module(module_name)
        except Exception as exc:  # pragma: no cover
            last_error = exc
            continue
        for attr_name in attr_names:
            if hasattr(module, attr_name):
                return getattr(module, attr_name)
    candidates = ", ".join(module_names)
    attrs = ", ".join(attr_names)
    raise AssertionError(f"Could not resolve any of [{attrs}] from [{candidates}]") from last_error


def invoke_with_supported_kwargs(callable_obj: Any, /, **kwargs: Any) -> Any:
    signature = inspect.signature(callable_obj)
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return callable_obj(**kwargs)
    filtered = {key: value for key, value in kwargs.items() if key in signature.parameters}
    if filtered:
        return callable_obj(**filtered)
    return callable_obj()


def call_with_batch(callable_obj: Any, batch: Any) -> Any:
    attempts = [
        lambda: callable_obj(batch),
        lambda: callable_obj(batch=batch),
        lambda: callable_obj(input_batch=batch),
        lambda: callable_obj(inputs=batch),
        lambda: callable_obj(features=batch),
    ]
    if isinstance(batch, dict):
        attempts.append(lambda: callable_obj(**batch))

    last_error: Exception | None = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise TypeError("No batch invocation attempts were made")


@pytest.fixture(scope="session")
def toy_polymer_examples() -> list[dict[str, Any]]:
    return read_jsonl(FIXTURE_DIR / "polymer_examples.jsonl")


@pytest.fixture(scope="session")
def toy_polymer_example_dict(toy_polymer_examples: list[dict[str, Any]]) -> dict[str, Any]:
    return toy_polymer_examples[0]


@pytest.fixture(scope="session")
def toy_polymer_example_dict_alt(toy_polymer_examples: list[dict[str, Any]]) -> dict[str, Any]:
    return toy_polymer_examples[1]


@pytest.fixture(scope="session")
def toy_polymer_example_dict_third(toy_polymer_examples: list[dict[str, Any]]) -> dict[str, Any]:
    return toy_polymer_examples[2]
