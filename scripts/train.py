#!/usr/bin/env python3
"""Train the any-to-any polymer model.

This wrapper delegates to `poly_any2any.cli.train.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.train import main


if __name__ == "__main__":
    raise SystemExit(main())
