from __future__ import annotations

import json
from pathlib import Path

from poly_any2any.cli._hydra import load_config
from poly_any2any.cli.common import output_root
from poly_any2any.cli.evaluate import run_eval_from_cfg
from poly_any2any.cli.train import run_train_from_cfg


def _run(cfg) -> int:
    study_name = str(getattr(cfg.ablation, "name", "default"))
    ablation_dir = output_root(cfg) / "ablations" / study_name
    ablation_dir.mkdir(parents=True, exist_ok=True)
    summary = {"ablation": study_name, "enabled": bool(getattr(cfg.ablation, "enabled", False))}
    (Path(ablation_dir) / "spec.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run_train_from_cfg(cfg)
    run_eval_from_cfg(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    return _run(load_config())
