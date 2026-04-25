from __future__ import annotations

import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_config(overrides: list[str] | None = None) -> DictConfig:
    config_dir = repo_root() / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="config", overrides=overrides or sys.argv[1:])
