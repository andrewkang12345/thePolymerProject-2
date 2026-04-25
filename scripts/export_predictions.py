#!/usr/bin/env python3
"""Export model predictions and support outputs.

This wrapper delegates to `poly_any2any.cli.export_predictions.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.export_predictions import main


if __name__ == "__main__":
    raise SystemExit(main())
