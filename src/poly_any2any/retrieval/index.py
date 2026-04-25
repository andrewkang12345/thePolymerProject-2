from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class RetrievalIndex:
    ids: list[str]
    matrix: np.ndarray
    nn: NearestNeighbors

    def query(self, vector: np.ndarray, k: int = 5) -> dict[str, Any]:
        distances, indices = self.nn.kneighbors(vector.reshape(1, -1), n_neighbors=min(k, len(self.ids)))
        return {
            "ids": [self.ids[int(idx)] for idx in indices[0]],
            "distances": [float(value) for value in distances[0]],
        }


def build_retrieval_index(
    embeddings: dict[str, list[float]] | dict[str, np.ndarray],
    *,
    output_path: str | Path | None = None,
) -> RetrievalIndex:
    ids = list(embeddings.keys())
    matrix = np.asarray(list(embeddings.values()), dtype=float)
    nn = NearestNeighbors(metric="euclidean")
    nn.fit(matrix)
    index = RetrievalIndex(ids=ids, matrix=matrix, nn=nn)
    if output_path is not None:
        payload = {"ids": ids, "matrix": matrix.tolist()}
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    return index
