"""FlatIndex: exact brute-force search, the ground truth for every approximate index."""

from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import CHUNK_QUERIES, MISSING_ID, Index
from vectorforge.metrics import dot_product, normalize, squared_euclidean
from vectorforge.persistence import load_folder, rebuilding, save_folder
from vectorforge.store import RowFilter, VectorStore
from vectorforge.threads import run_chunks
from vectorforge.topk import topk

# search_batch works on chunks of queries: each needs a (chunk, N) float32 distance matrix
# (4 B per score) plus argpartition's (chunk, N) int64 indices (8 B per score).
_BYTES_PER_SCORE = 12
_CHUNK_BYTES = 64 * 2**20  # at most this much per chunk, and every thread works on one chunk
# Copying a row into a new matrix takes as long as scoring it for about 3 queries (100K x 128).
_COPY_COST = 3


class FlatIndex(Index):
    """Exact search: score every query against every stored vector and keep the k best.

    It never misses a neighbour (recall 1.0 by definition), so every approximate index is
    measured against it. It reuses what the VectorStore prepared at insert time: the stored
    ||x||^2 for "l2", and unit-length vectors for "cosine" (so cosine distance = 1 - q_unit . x,
    with no per-query normalisation of the N stored vectors).

    Complexity:
        build, add          O(ND)
        search              O(ND) for distances (one BLAS call) + O(N + k log k) for top-k
        search_batch of Q   O(QND), in chunks of queries: at most ~64 MiB more per thread
        with a filter       m rows pass: O(mD) to copy them + O(QmD), or O(QND) if most pass
        delete of B         O(B + tombstones); N above counts dead rows too, until compact, O(ND)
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

    # --- deleting (see Index.delete and Index.compact) ------------------------------------

    @property
    def dead_fraction(self) -> float:
        return self._store.dead_fraction

    def delete(self, ids: ArrayLike, *, auto_compact: bool = True) -> None:
        self._store.delete(ids)
        if auto_compact:
            self._compact_if_needed()

    def compact(self) -> None:
        if len(self._store.dead_rows):
            self._store.compact()

    # --- saving and loading (see Index.save and Index.load) ------------------------------

    def save(self, path: str | Path, *, metadata: np.ndarray | None = None) -> None:
        header = {"type": "flat", **self._store.saved_header(), "params": {}}
        save_folder(path, header, self._store.saved_arrays(), metadata)

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """O(N) with mmap (the ids), O(ND) without. Every search reads all the vectors, so mmap
        only moves the reading from here to the first search."""
        header, arrays = load_folder(path, "flat", mmap=mmap)
        with rebuilding(path):
            index = cls(header["dim"], header["metric"], **header["params"])
            index._store = VectorStore.from_saved(header, arrays)
        return index

    # --- searching ---------------------------------------------------------------------

    def search(
        self, query: ArrayLike, k: int, *, allowed: RowFilter | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query: a batch of one, so one code path."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError(f"query must have shape (D,), got {query.shape}; use search_batch")
        ids, dists = self.search_batch(query[None, :], k, allowed=allowed)
        return ids[0], dists[0]

    def search_batch(
        self,
        queries: ArrayLike,
        k: int,
        *,
        allowed: RowFilter | None = None,
        n_threads: int = 1,
        chunk_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of each query: ids (Q, k) and distances (Q, k), best first.

        Queries are processed `chunk_size` at a time (default: CHUNK_QUERIES, or as many as fit in
        ~64 MiB), each chunk as one matrix multiply followed by one top-k over its rows.
        """
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2:
            raise ValueError(f"queries must have shape (Q, D), got {queries.shape}")
        if queries.shape[1] != self.dim:
            raise ValueError(f"dimension mismatch: {queries.shape[1]} vs {self.dim}")
        self._check_filter(allowed)
        return scan(self._store, queries, k, allowed, n_threads, chunk_size)


def scan(
    store: VectorStore,
    queries: np.ndarray,
    k: int,
    allowed: RowFilter | None = None,
    n_threads: int = 1,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact search over a store's live rows, or over the rows that pass a filter.

    A function of its own because IVF and HNSW use it too, for filters that few vectors pass.

    Two ways to leave rows out. Copy the others into a smaller matrix and score only that; or
    score every row in one matrix multiply and set the distances of the rows to leave out to
    +inf. One copy serves all queries. So with m of N rows passing and Q queries, copying wins
    if m x (Q + 3) < N x Q: below ~25% for one query, almost always for a large batch.
    """
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    X, sq_norms, row_to_id = store.vectors, store.sq_norms, store.row_to_id
    n, out = store.n_rows, store.dead_rows
    if allowed is not None:
        if len(allowed.rows) * (len(queries) + _COPY_COST) < n * len(queries):
            rows, out = allowed.rows, out[:0]
            X, sq_norms, row_to_id, n = X[rows], sq_norms[rows], row_to_id[rows], len(rows)
        else:
            out = np.flatnonzero(~allowed.mask)  # dead rows are among them
            row_to_id = np.where(allowed.mask, row_to_id, MISSING_ID)
    if chunk_size is None:
        chunk_size = min(CHUNK_QUERIES, max(1, _CHUNK_BYTES // (_BYTES_PER_SCORE * max(n, 1))))
    # Where a query has fewer than k results, the places that are left stay as padding.
    ids = np.full((len(queries), k), MISSING_ID, dtype=np.int64)
    dists = np.full((len(queries), k), np.inf, dtype=np.float32)

    def search_chunk(start: int, stop: int) -> None:
        d = store_distances(queries[start:stop], X, sq_norms, store.metric)
        # At +inf a row loses to every row that may be returned. If there are too few of those,
        # its id (-1) and distance (+inf) are exactly the usual padding.
        d[:, out] = np.inf
        rows, best = topk(d, k)
        ids[start:stop, : rows.shape[1]] = row_to_id[rows]  # rows -> the user's ids
        dists[start:stop, : rows.shape[1]] = best

    run_chunks(search_chunk, len(queries), chunk_size, n_threads)
    return ids, dists


def store_distances(
    queries: np.ndarray, vectors: np.ndarray, sq_norms: np.ndarray, metric: str
) -> np.ndarray:
    """(Q, N) distances, smaller = more similar, to vectors prepared the VectorStore way.

    "Prepared": unit length for "cosine", and sq_norms = ||x||^2 of every row for "l2".
    The vectors can be a whole store (FlatIndex), the rows of a few cells, or IVF's
    centroids: they only need to be prepared the same way. Queries are raw (not normalised).
    """
    if metric == "l2":
        return squared_euclidean(queries, vectors, x_sq_norms=sq_norms)
    if metric == "cosine":  # vectors are already unit length: only the query is normalised
        sims = dot_product(normalize(queries), vectors)
        np.clip(sims, -1, 1, out=sims)
        return np.subtract(1, sims, out=sims)
    dots = dot_product(queries, vectors)  # "dot"
    return np.negative(dots, out=dots)
