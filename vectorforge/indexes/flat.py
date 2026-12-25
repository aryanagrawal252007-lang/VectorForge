"""FlatIndex: exact brute-force search, the ground truth for every approximate index."""

from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import Index, pad_results
from vectorforge.metrics import dot_product, normalize, squared_euclidean
from vectorforge.store import VectorStore
from vectorforge.topk import topk

# search_batch works on chunks of queries: each needs a (chunk, N) float32 distance matrix
# (4 B per score) plus argpartition's (chunk, N) int64 indices (8 B per score).
_BYTES_PER_SCORE = 12
_CHUNK_BYTES = 256 * 2**20  # ~256 MiB of working memory per chunk


class FlatIndex(Index):
    """Exact search: score every query against every stored vector and keep the k best.

    It never misses a neighbour (recall 1.0 by definition), so every approximate index is
    measured against it. It reuses what the VectorStore prepared at insert time: the stored
    ||x||^2 for "l2", and unit-length vectors for "cosine" (so cosine distance = 1 - q_unit . x,
    with no per-query normalisation of the N stored vectors).

    Complexity:
        build, add          O(ND)
        search              O(ND) for distances (one BLAS call) + O(N + k log k) for top-k
        search_batch of Q   O(QND), in chunks of queries so working memory stays ~256 MiB
        memory              the store: N x D x 4 B + 12 B per vector + ~100 B per id (dict)
    """

    def __init__(self, dim: int, metric: str = "l2") -> None:
        self._store = VectorStore(dim, metric)

    @property
    def dim(self) -> int:
        return self._store.dim

    @property
    def metric(self) -> str:
        return self._store.metric

    def __len__(self) -> int:
        return len(self._store)

    @property
    def nbytes(self) -> int:
        return self._store.nbytes

    # --- building ----------------------------------------------------------------------

    def build(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Replace the contents. If the new data is invalid, the old contents are kept."""
        store = VectorStore(self.dim, self.metric)
        store.add_batch(ids, vectors)  # raises before we touch self._store
        self._store = store

    def add(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        self._store.add_batch(ids, vectors)

    def delete(self, ids: ArrayLike) -> None:
        raise NotImplementedError("deleting vectors comes in step 21 (tombstones + compact)")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("saving indexes comes in step 20 (header.json + .npy)")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        raise NotImplementedError("loading indexes comes in step 20 (header.json + .npy)")

    # --- searching ---------------------------------------------------------------------

    def search(self, query: ArrayLike, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query: a batch of one, so one code path."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError(f"query must have shape (D,), got {query.shape}; use search_batch")
        ids, dists = self.search_batch(query[None, :], k)
        return ids[0], dists[0]

    def search_batch(
        self, queries: ArrayLike, k: int, *, chunk_size: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of each query: ids (Q, k) and distances (Q, k), best first.

        Queries are processed `chunk_size` at a time (default: as many as fit in ~256 MiB),
        each chunk as one matrix multiply followed by one top-k over its rows.
        """
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2:
            raise ValueError(f"queries must have shape (Q, D), got {queries.shape}")
        n = len(self._store)
        if chunk_size is None:
            chunk_size = max(1, _CHUNK_BYTES // (_BYTES_PER_SCORE * max(n, 1)))
        ids_parts, dist_parts = [], []
        # max(Q, 1): with zero queries the loop still runs once (on an empty chunk), so the
        # result has the right (0, k) shape and a bad k is still rejected by topk.
        for start in range(0, max(len(queries), 1), chunk_size):
            dists = self._distances(queries[start : start + chunk_size])
            rows, best = topk(dists, k)
            ids_parts.append(self._store.row_to_id[rows])  # rows -> the user's ids
            dist_parts.append(best)
        return pad_results(np.concatenate(ids_parts), np.concatenate(dist_parts), k)

    def _distances(self, queries: np.ndarray) -> np.ndarray:
        """(Q, N) distances, smaller = more similar, using what the store precomputed."""
        X = self._store.vectors
        if self.metric == "l2":
            return squared_euclidean(queries, X, x_sq_norms=self._store.sq_norms)
        if self.metric == "cosine":  # stored vectors are already unit length
            sims = dot_product(normalize(queries), X)
            np.clip(sims, -1, 1, out=sims)
            return np.subtract(1, sims, out=sims)
        dots = dot_product(queries, X)  # "dot"
        return np.negative(dots, out=dots)
