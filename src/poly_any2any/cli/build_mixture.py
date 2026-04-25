from __future__ import annotations

import json

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import build_mixture_artifacts


def _run(cfg) -> int:
    artifacts = build_mixture_artifacts(cfg)
    print(json.dumps(artifacts, indent=2))
    return 0


def main() -> int:
    return _run(load_config())
