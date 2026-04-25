from __future__ import annotations

import json

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import normalize_sources


def _run(cfg) -> int:
    results = normalize_sources(cfg)
    print(json.dumps(results, indent=2))
    return 0


def main() -> int:
    return _run(load_config())
