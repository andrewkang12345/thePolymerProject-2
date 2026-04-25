#!/usr/bin/env python3
"""Build a normalized training mixture from one or more source datasets.

This wrapper delegates to `poly_any2any.cli.build_mixture.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.build_mixture import main


if __name__ == "__main__":
    raise SystemExit(main())
