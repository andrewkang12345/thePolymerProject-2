#!/usr/bin/env python3
"""Build a retrieval index for novelty and analog support.

This wrapper delegates to `poly_any2any.cli.build_retrieval_index.main`.
"""

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from poly_any2any.cli.build_retrieval_index import main


if __name__ == "__main__":
    raise SystemExit(main())
