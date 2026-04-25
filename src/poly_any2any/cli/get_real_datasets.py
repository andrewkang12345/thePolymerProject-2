from __future__ import annotations

import json

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import data_root, source_names_from_cfg
from poly_any2any.data.acquisition import fetch_sources


def _run(cfg) -> int:
    summary = fetch_sources(data_root(cfg), source_names_from_cfg(cfg))
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    return _run(load_config())
