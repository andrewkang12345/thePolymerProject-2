"""Portable path resolution for the p1m_pretrain_experiments dependency.

`poly_any2any` depends on the `p1m_pretrain_experiments` repo for tokenizers,
backbones, and pretrained checkpoints.  We resolve its location with this
priority order so the code runs out of the box for anyone with both repos
checked out side by side:

1. Environment variable ``P1M_PRETRAIN_ROOT`` (explicit override).
2. Sibling directory next to the ``poly_any2any`` repo root
   (``../p1m_pretrain_experiments`` relative to this file).
3. Legacy hardcoded fallback ``/mnt/data/p1m_pretrain_experiments``.

The ``src`` subdirectory is what most callers want to put on ``PYTHONPATH``;
``p1m_src_path()`` returns that.
"""
from __future__ import annotations

import os
from pathlib import Path

# This file lives at: <repo_root>/src/poly_any2any/utils/paths.py
# So <repo_root> is parents[3].
_REPO_ROOT = Path(__file__).resolve().parents[3]

_LEGACY_P1M_ROOT = Path("/mnt/data/p1m_pretrain_experiments")


_MISSING_HINT = (
    "Could not locate the `p1m_pretrain_experiments` repository.\n"
    "poly_any2any depends on it for tokenizers, backbones, and pretrained\n"
    "checkpoints.  Resolve by either:\n"
    "  1. Cloning it next to this repo (sibling dir `../p1m_pretrain_experiments`), or\n"
    "  2. Setting the environment variable `P1M_PRETRAIN_ROOT=/path/to/p1m_pretrain_experiments`.\n"
    "Repo: https://github.com/<your-org>/p1m_pretrain_experiments"
)


def p1m_root_path(strict: bool = False) -> Path:
    """Return the resolved root directory of the p1m_pretrain_experiments repo.

    Args:
        strict: if True, raise FileNotFoundError when the repo cannot be found.
            Default False so callers can still construct argparse defaults
            even when the repo is absent (the error surfaces later when the
            path is actually used).
    """
    env = os.environ.get("P1M_PRETRAIN_ROOT")
    if env:
        path = Path(env).expanduser().resolve()
        if strict and not path.is_dir():
            raise FileNotFoundError(f"P1M_PRETRAIN_ROOT={env} does not exist.\n\n" + _MISSING_HINT)
        return path
    sibling = (_REPO_ROOT.parent / "p1m_pretrain_experiments").resolve()
    if sibling.is_dir():
        return sibling
    if _LEGACY_P1M_ROOT.is_dir():
        return _LEGACY_P1M_ROOT
    if strict:
        raise FileNotFoundError(_MISSING_HINT)
    return sibling  # return the sibling path even if missing (caller may want to print it)


def p1m_src_path(strict: bool = False) -> Path:
    """Path to the ``src`` directory of p1m_pretrain_experiments (importable)."""
    return p1m_root_path(strict=strict) / "src"
