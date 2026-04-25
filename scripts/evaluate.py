#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the configured benchmark suite.

This wrapper delegates to `poly_any2any.cli.evaluate.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.evaluate import main


if __name__ == "__main__":
    raise SystemExit(main())
