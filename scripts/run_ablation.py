#!/usr/bin/env python3
"""Run a configured ablation study.

This wrapper delegates to `poly_any2any.cli.run_ablation.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.run_ablation import main


if __name__ == "__main__":
    raise SystemExit(main())
