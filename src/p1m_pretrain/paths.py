"""Lean ``paths`` module for the vendored copy of ``p1m_pretrain``.

The upstream version of this module reads a ``paths.txt`` config file with
paths for all ancillary repos (transpolymer, mmpolymer, smi_ted, etc.).  Those
paths are only needed for the legacy backbones we don't use here.

For poly_any2any we only need:
- ``cache_dir``: where the HF tokenizer snapshots are cached.
- Stub paths for the legacy fields so the upstream module-level constants
  in ``upstream.py`` don't crash at import.  Functions that actually use
  those fields (e.g. ``load_transpolymer_*``) will still error if invoked,
  which is the correct behavior since we don't bundle those checkpoints.

Override ``cache_dir`` via ``P1M_CACHE_DIR`` env var, otherwise it defaults to
``<poly_any2any_root>/cache`` (the same location the original code used).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


_THIS_FILE = Path(__file__).resolve()
# This file lives at: <repo_root>/src/p1m_pretrain/paths.py
# So <repo_root> is parents[2].
_REPO_ROOT = _THIS_FILE.parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    paths_file: Path
    project_root: Path
    data_root: Path
    poly_any2any_root: Path
    transpolymer_repo: Path
    mmpolymer_repo: Path
    mmpolymer_data_root: Path
    bigsmiles_repo: Path
    graphdit_root: Path
    wandb_root: Path

    @property
    def cache_dir(self) -> Path:
        return self.project_root / "cache"

    @property
    def outputs_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def checkpoints_dir(self) -> Path:
        return self.project_root / "checkpoints"

    @property
    def downstream_results_dir(self) -> Path:
        return self.project_root / "downstream_results"

    @property
    def openpolymer_dir(self) -> Path:
        return self.project_root / "openPolymer"

    @property
    def smi_ted_dir(self) -> Path:
        return self.checkpoints_dir / "smi_ted"

    @property
    def pi1m_csv(self) -> Path:
        return self.poly_any2any_root / "data" / "raw" / "pi1m" / "original" / "PI1M_v2.csv"

    @property
    def external_jsonl_specs(self) -> tuple[tuple[str, str, str], ...]:
        raw_root = self.poly_any2any_root / "data" / "raw"
        return (
            (str(raw_root / "openpoly" / "openpoly.jsonl"), "openpoly", "PSMILES"),
            (str(raw_root / "polymetrix" / "polymetrix.jsonl"), "polymetrix", "PSMILES"),
            (str(raw_root / "radonpy" / "radonpy.jsonl"), "radonpy", "smiles"),
            (str(raw_root / "bigsmiles_conversion" / "bigsmiles_conversion.jsonl"), "bigsmiles_conversion", "SMILES"),
        )


@lru_cache(maxsize=1)
def get_paths(paths_file: str | Path | None = None) -> ProjectPaths:
    """Return ProjectPaths.  Vendored lean implementation:
    - ``cache_dir`` honors ``P1M_CACHE_DIR`` env var, else defaults to ``<repo>/cache``.
    - All legacy ancillary-repo paths are stubs (``<repo>/_unbundled/<name>``) — only
      the functions that actually open those files will fail (rare in poly_any2any).
    """
    cache_root = os.environ.get("P1M_CACHE_DIR")
    project_root = Path(cache_root).expanduser().resolve().parent if cache_root else _REPO_ROOT
    poly_any2any_root = Path(os.environ.get("POLY_ANY2ANY_ROOT", _REPO_ROOT)).expanduser().resolve()

    stub = project_root / "_unbundled"

    return ProjectPaths(
        paths_file=Path("<vendored: no paths.txt>"),
        project_root=project_root,
        data_root=poly_any2any_root / "data",
        poly_any2any_root=poly_any2any_root,
        transpolymer_repo=stub / "transpolymer",
        mmpolymer_repo=stub / "mmpolymer",
        mmpolymer_data_root=stub / "MMPolymer" / "dataset" / "data",
        bigsmiles_repo=stub / "bigsmiles_repo",
        graphdit_root=stub / "Graph-DiT",
        wandb_root=project_root / "cache" / "wandb",
    )
