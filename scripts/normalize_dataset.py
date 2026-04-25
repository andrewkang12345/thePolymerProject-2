#!/usr/bin/env python3
"""Normalize a raw polymer dataset into the shared schema.

This wrapper delegates to `poly_any2any.cli.normalize_dataset.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.normalize_dataset import main


if __name__ == "__main__":
    raise SystemExit(main())
