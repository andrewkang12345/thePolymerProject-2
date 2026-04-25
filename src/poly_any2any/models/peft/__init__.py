"""PEFT helpers."""

from __future__ import annotations


def peft_available() -> bool:
    try:
        import peft  # noqa: F401
    except Exception:
        return False
    return True
