"""FlatIndex: exact brute-force search, the ground truth for every approximate index."""

from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import CHUNK_QUERIES, MISSING_ID, Index
from vectorforge.metrics import dot_product, normalize, squared_euclidean, squared_norms
from vectorforge.persistence import load_folder, rebuilding, save_folder
from vectorforge.quantize import ProductQuantizer, ScalarQuantizer
from vectorforge.store import RowFilter, VectorStore, check_searchable
from vectorforge.threads import run_chunks
from vectorforge.topk import topk

# search_batch works on chunks of queries: each needs a (chunk, N) float32 distance matrix
# (4 B per score) plus argpartition's (chunk, N) int64 indices (8 B per score).
_BYTES_PER_SCORE = 12
_CHUNK_BYTES = 64 * 2**20  # at most this much per chunk, and every thread works on one chunk
# Copying a row into a new matrix takes as long as scoring it for about 3 queries (100K x 128).
_COPY_COST = 3
# int8: up to this many queries at once are scored by the compiled loop, more by a matrix multiply
# on decoded blocks of rows, which costs the decoding once for all of them (_code_dots). Measured
# at 2K, 10K and 100K vectors: the loop is faster for 8 queries, the matrix multiply for 16.
_FEW_QUERIES = 8
_BLOCK_ROWS = 1024  # 512 KB of floats at D = 128, which stays in the processor's cache


class FlatIndex(Index):
    """Exact search: score every query against every stored vector and keep the k best.

    It never misses a neighbour (recall 1.0 by definition), so every approximate index is
    measured against it. It reuses what the VectorStore prepared at insert time: the stored
    ||x||^2 for "l2", and unit-length vectors for "cosine" (so cosine distance = 1 - q_unit . x,
    with no per-query normalisation of the N stored vectors).

    storage="int8" keeps 1 byte per number instead of 4. The search is still over every vector, but
    the vectors are rounded (vectorforge.quantize), so it misses some true neighbours: about 3 of
    100 in E14. `build` finds the range of the values, so it has to come before the first `add`.

    Complexity:
        build, add          O(ND)
        search              O(ND) for distances (one BLAS call) + O(N + k log k) for top-k
        search_batch of Q   O(QND), in chunks of queries: at most ~64 MiB more per thread
        with a filter       m rows pass: O(mD) to copy them + O(QmD), or O(QND) if most pass
        delete of B         O(B + tombstones); N above counts dead rows too, until compact, O(ND)
        memory              the store: N x D x 4 B (int8: 1 B) + 12 B per vector + ~100 B per id (dict)
    """

    _type = "flat"  # what a saved index's header calls it

    def __init__(self, dim: int, metric: str = "l2", *, storage: str = "float32") -> None:
        check_searchable(storage)
        self._store = VectorStore(dim, metric, storage=storage)

    @property
    def dim(self) -> int:
        return self._store.dim

    @property
    def metric(self) -> str:
        return self._store.metric

    @property
    def storage(self) -> str:
        """How the vectors are kept: "float32" or "int8"."""
        return self._store.storage

    def __len__(self) -> int:
        return len(self._store)

    @property
    def nbytes(self) -> int:
        return self._store.nbytes

    # --- building ----------------------------------------------------------------------

    def build(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Replace the contents. If the new data is invalid, the old contents are kept."""
        store = self._store.empty()
        store.add_batch(ids, vectors, train=True)  # raises before we touch self._store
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
        header = {"type": self._type, **self._store.saved_header(), "params": {}}
        save_folder(path, header, self._store.saved_arrays(), metadata)

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """O(N) with mmap (the ids), O(ND) without. Every search reads all the vectors, so mmap
        only moves the reading from here to the first search."""
        header, arrays = load_folder(path, cls._type, mmap=mmap)
        with rebuilding(path):
            index = cls.__new__(cls)  # its settings are the store's: storage, and those of PQ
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
    X, sq_norms, row_to_id = store.data, store.sq_norms, store.row_to_id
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
    if n == 0:  # a store of codes that never learned what they mean cannot score anything
        return ids, dists

    def search_chunk(start: int, stop: int) -> None:
        d = store_distances(queries[start:stop], X, sq_norms, store.metric, store.quantizer)
        # At +inf a row loses to every row that may be returned. If there are too few of those,
        # its id (-1) and distance (+inf) are exactly the usual padding.
        d[:, out] = np.inf
        rows, best = topk(d, k)
        ids[start:stop, : rows.shape[1]] = row_to_id[rows]  # rows -> the user's ids
        dists[start:stop, : rows.shape[1]] = best

    run_chunks(search_chunk, len(queries), chunk_size, n_threads)
    return ids, dists


def store_distances(
    queries: np.ndarray,
    vectors: np.ndarray,
    sq_norms: np.ndarray,
    metric: str,
    quantizer: ScalarQuantizer | ProductQuantizer | None = None,
) -> np.ndarray:
    """(Q, N) distances, smaller = more similar, to vectors prepared the VectorStore way.

    "Prepared": unit length for "cosine", and sq_norms = ||x||^2 of every row for "l2".
    The vectors can be a whole store (FlatIndex), the rows of a few cells, or IVF's
    centroids: they only need to be prepared the same way. Queries are raw (not normalised).

    With a quantizer, `vectors` are its codes, and the distances are those to the vectors that the
    codes stand for. The formulas are the same: only the dot products are computed another way.
    """
    if metric == "cosine":  # vectors are already unit length: only the query is normalised
        queries = normalize(queries)
    if quantizer is not None:
        if isinstance(quantizer, ProductQuantizer):
            dots = _table_sums(quantizer.tables(queries, metric), vectors)
            if metric == "l2":
                return dots  # the tables hold squared distances already
        else:
            dots = _code_dots(queries, vectors, quantizer)
        return distances_from_dots(dots, queries, sq_norms, metric)
    if metric == "l2":
        return squared_euclidean(queries, vectors, x_sq_norms=sq_norms)
    return distances_from_dots(dot_product(queries, vectors), queries, None, metric)


def distances_from_dots(
    dots: np.ndarray, queries: np.ndarray, sq_norms: np.ndarray | None, metric: str
) -> np.ndarray:
    """(Q, N) distances from the (Q, N) dot products of queries and vectors, which are overwritten.

    sq_norms: ||x||^2 of the vectors. Vectors that stand for others by rounding are not exactly
    unit length for "cosine", so it divides by their length; None says that they are. The queries
    are normalised for "cosine" already.
    """
    if metric == "l2":  # as in squared_euclidean: ||q||^2 - 2 q.x + ||x||^2
        dots *= -2
        dots += squared_norms(queries)[:, None]
        dots += sq_norms
        return np.maximum(dots, 0, out=dots)
    if metric == "cosine":
        if sq_norms is not None:
            dots /= np.sqrt(sq_norms)
        np.clip(dots, -1, 1, out=dots)
        return np.subtract(1, dots, out=dots)
    return np.negative(dots, out=dots)  # "dot"


def _code_dots(
    queries: np.ndarray, codes: np.ndarray, quantizer: ScalarQuantizer, compiled: bool | None = None
) -> np.ndarray:
    """(Q, N): q . x for every vector x that the codes stand for.

    Two ways, because neither is always better (E14). BLAS cannot multiply bytes, so a matrix
    multiply needs floats: decoding a block of rows costs time once, for all the queries. A
    compiled loop reads the bytes directly, with no such cost, but each of its products is slower.
    So the loop takes few queries, the matrix multiply many. `compiled` is for tests; None decides
    by the number of queries, and without Numba it is always the matrix multiply.
    """
    weights, offsets = quantizer.weights(queries)
    dots = np.empty((len(queries), len(codes)), dtype=np.float32)
    fast = None
    if compiled or (compiled is None and len(queries) <= _FEW_QUERIES):
        try:
            # Imported here and not at the top of the file, because Numba is optional.
            from vectorforge.indexes import hnsw_fast as fast
        except ImportError:
            if compiled:
                raise
    if fast is not None:
        fast.code_dots(np.ascontiguousarray(weights), np.ascontiguousarray(codes), dots)
    else:
        for start in range(0, len(codes), _BLOCK_ROWS):
            block = codes[start : start + _BLOCK_ROWS].astype(np.float32)
            np.matmul(weights, block.T, out=dots[:, start : start + _BLOCK_ROWS])
    dots += offsets[:, None]
    return dots


def _table_sums(tables: np.ndarray, codes: np.ndarray, compiled: bool | None = None) -> np.ndarray:
    """(Q, N): for every query and code, the entries of its m tables that the code names, added up.

    tables (Q, m, k), codes (N, m). There is nothing to share between queries as in a matrix
    multiply: each has its own tables. The NumPy version collects one piece at a time, for a block
    of rows. Both add the pieces in the same order, so they give the same numbers, bit for bit.
    `compiled` is for tests; None means compiled if Numba is installed.
    """
    sums = np.empty((len(tables), len(codes)), dtype=np.float32)
    if compiled is not False:
        try:
            from vectorforge.indexes.pq_fast import table_sums
        except ImportError:
            if compiled:
                raise
        else:
            table_sums(tables, np.ascontiguousarray(codes), sums)
            return sums
    for start in range(0, len(codes), _BLOCK_ROWS):
        block = codes[start : start + _BLOCK_ROWS]
        total = sums[:, start : start + _BLOCK_ROWS]
        total[:] = 0
        for j in range(codes.shape[1]):
            total += tables[:, j][:, block[:, j]]
    return sums
