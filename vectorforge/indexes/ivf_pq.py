"""IVFPQIndex: the cells of IVF, small codes to choose candidates, better vectors to order them."""

from collections.abc import Iterable, Iterator
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.flat import _table_sums, distances_from_dots
from vectorforge.indexes.hnsw_graph import _check_int
from vectorforge.indexes.ivf import IVFIndex, Lists, Trained, joined
from vectorforge.metrics import normalize, squared_norms
from vectorforge.persistence import check_array
from vectorforge.quantize import (
    LEVELS,
    PQ_TRAIN_SIZE,
    PQSettings,
    ProductQuantizer,
    training_rows,
)
from vectorforge.store import RowFilter, VectorStore, check_codebooks
from vectorforge.topk import topk

RERANK = 500  # candidates to look at again, if nothing else is asked for (E16)
_ENCODE_ROWS = 8192  # vectors encoded at a time, so that the temporary floats stay small


class IVFPQIndex(IVFIndex):
    """IVF whose cells are scanned by m-byte codes; the best candidates are then scored again.

    A search has three stages:
        1. cells     the nprobe cells nearest to the query, as in IVFIndex
        2. codes     a rough distance to every vector in them, by PQ codes of their residuals
        3. re-rank   the distance of the best `rerank` of them, by the vectors in the store

    Why residuals: r = x - c is what is left of a vector after its cell's centroid is taken away. If
    the data has clusters, residuals are much shorter than vectors. So the same 256 centroids per
    piece lie closer together, and the rounding error is smaller (E16).

    One table for all cells: with r' for the rounded residual, a code stands for x' = c + r', and

        ||q - x'||^2 = ||q||^2 - 2 q.c - 2 q.r' + ||x'||^2

    q.c is one number per cell. q.r' is m lookups in the tables of a query, which do not depend on
    the cell. ||x'||^2 is computed once, when the vector is added, and kept (4 bytes). Cosine and dot
    need the same three numbers. Tables of distances to residuals would be different for every cell.

    The codes are kept in the order of the lists, cell after cell. So a cell is one piece of memory;
    collecting its codes from all over the memory took longer than scoring them (E16). The price is
    that every add and delete puts all the codes in order again.

    `storage` is what the store keeps for stage 3:
        "int8"      1 byte per number (the default). It cannot find more than int8 can (E14: 0.97)
        "float32"   the exact vectors
        "none"      nothing, so there is no stage 3: `rerank` is 0, and asking for more is an error
    With load(mmap=True) the vectors stay on the disk. In memory are the codes, the lists and the id ->
    row dict, which is by far the largest of them: 146 bytes per vector, of which 20 for the codes.

    This index does not save memory against IVFIndex(storage="int8"): the codes come on top of the
    int8 vectors. It reads less memory per scanned vector, which pays only if many are scanned. It
    does save memory with "none", or with the vectors on the disk (DESIGN.md, step 27).

    A filter that few vectors pass is answered from the store, as in IVFIndex; without stage 3, by
    the codes of all the vectors that pass. Vectors with the same rough distance come in the order
    of their cells, the nearest first.

    Complexity (as in IVFIndex, k = 256 centroids per piece):
        build           IVF's + m x k-means on pq_train_size residuals + O(N k D) to encode all
        add of B        IVF's + O(B k D) + O(N m) to put the codes in order; delete too
        search          O(nlist x D) for the cells + O(k D) for the tables
                        + O(nprobe x N / nlist x m) lookups + O(rerank x D)
        memory          IVF's + (m + 4) B per vector + the codebooks, k x D x 4 B
    """

    _type = "ivfpq"

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        nlist: int | None = None,
        nprobe: int = 8,
        m: int = 16,
        *,
        rerank: int | None = None,
        storage: str = "int8",
        train_size: int | None = None,
        pq_train_size: int = PQ_TRAIN_SIZE,
        seed: int = 0,
    ) -> None:
        """m: bytes per code; it has to divide dim. rerank: None means 500, or 0 for storage "none"; it
        can be changed later. pq_train_size: residuals that k-means sees, at least 256; train_size
        is for the cells. A build with fewer than 256 vectors makes smaller codebooks (PQIndex)."""
        super().__init__(dim, metric, nlist, nprobe, train_size=train_size, seed=seed)
        self._store = VectorStore(dim, metric, storage=storage)  # "none" too
        _check_int("m", m, 1)
        _check_int("pq_train_size", pq_train_size, LEVELS)
        if dim % m:
            fits = [i for i in range(1, dim + 1) if dim % i == 0]
            raise ValueError(f"m must divide dim = {dim}, got {m}; possible: {fits}")
        self._pq = PQSettings(int(m), int(pq_train_size), seed)
        self._requested_rerank = None if rerank is None else self._check_rerank(rerank)
        self._quantizer: ProductQuantizer | None = None  # of residuals; once trained
        # Both in the order of self._lists.order, so without the dead rows:
        self._codes = np.empty((0, m), dtype=np.uint8)
        self._code_sq_norms = np.empty(0, dtype=np.float32)  # ||x'||^2

    # --- read-only information -----------------------------------------------------

    @property
    def storage(self) -> str:
        """How the vectors for re-ranking are kept: "int8", "float32" or "none"."""
        return self._store.storage

    @property
    def m(self) -> int:
        """Pieces per residual, and so bytes per code."""
        return self._pq.m

    @property
    def rerank(self) -> int:
        """Candidates scored again per query. 0: none, the codes decide. A number below k counts as
        k, so that all distances of one result come from the same vectors. Can be changed freely."""
        if self._requested_rerank is None:
            return 0 if self.storage == "none" else RERANK
        return self._requested_rerank

    @rerank.setter
    def rerank(self, value: int) -> None:
        self._requested_rerank = self._check_rerank(value)

    def _check_rerank(self, rerank: int) -> int:
        _check_int("rerank", rerank, 0)
        if rerank and self.storage == "none":
            raise ValueError(
                f"rerank = {rerank} needs vectors, but storage 'none' keeps none: use rerank=0, or "
                "build the index with storage 'int8' or 'float32'"
            )
        return int(rerank)

    @property
    def nbytes(self) -> int:
        """As for every index, memory-mapped vectors are counted too, although they are on the disk."""
        books = 0 if self._quantizer is None else self._quantizer.nbytes
        return super().nbytes + self._codes.nbytes + self._code_sq_norms.nbytes + books

    # --- building ----------------------------------------------------------------------

    def build(self, ids: ArrayLike, vectors: ArrayLike, *, n_threads: int = 1) -> None:
        """Train the cells, then the codes on what is left of the vectors in them. Invalid data
        keeps the old index. `n_threads` is for the cells (IVFIndex.build)."""
        new = self._train(ids, vectors, n_threads)
        some = training_rows(len(new.X), self._pq)
        quantizer = ProductQuantizer.train(new.X[some] - new.centroids[new.labels[some]], self._pq)
        codes = _encode(quantizer, new.X, new.centroids, new.labels, self.metric)
        self._take_over(new, quantizer, *codes)

    def _take_over(
        self,
        new: Trained,
        quantizer: ProductQuantizer,
        codes: np.ndarray,
        code_sq_norms: np.ndarray,
    ) -> None:
        super()._take_over(new)
        self._quantizer = quantizer
        self._put_in_order(codes, code_sq_norms)

    def _by_row(self) -> tuple[np.ndarray, np.ndarray]:
        """The codes and lengths by row number, as long as the lists are not changed yet."""
        n, order = self._store.n_rows, self._lists.order
        codes, sq_norms = np.zeros((n, self.m), np.uint8), np.zeros(n, np.float32)
        codes[order], sq_norms[order] = self._codes, self._code_sq_norms
        return codes, sq_norms

    def _put_in_order(self, codes: np.ndarray, sq_norms: np.ndarray) -> None:
        """Take over codes that are by row number, in the order of the lists."""
        order = self._lists.order
        self._codes, self._code_sq_norms = codes[order], sq_norms[order]

    def _append(self, ids: ArrayLike, vectors: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        old = self._by_row()
        X, labels = super()._append(ids, vectors)
        new = _encode(self._quantizer, X, self._centroids, labels, self.metric)
        self._put_in_order(*(np.concatenate(both) for both in zip(old, new, strict=True)))
        return X, labels

    def _take_out(self, rows: np.ndarray) -> None:
        by_row = self._by_row()
        super()._take_out(rows)
        self._put_in_order(*by_row)

    def _keep(self, rows: np.ndarray) -> None:
        # The live rows stay in the same order, and so do the lists: the codes are right already.
        super()._keep(rows)

    # --- saving and loading (see Index.save and Index.load) ------------------------------

    def _saved_params(self) -> dict[str, Any]:
        own = {"m": self.m, "rerank": self._requested_rerank, "pq_train_size": self._pq.train_size}
        return super()._saved_params() | own

    def _saved_cells(self) -> dict[str, np.ndarray]:
        return super()._saved_cells() | {
            "pq_codes": self._codes,
            "pq_codebooks": self._quantizer.codebooks,
            "pq_sq_norms": self._code_sq_norms,
        }

    def _load_cells(self, arrays: dict[str, np.ndarray]) -> None:
        super()._load_cells(arrays)
        n = len(self._lists.order)
        codes = check_array(arrays, "pq_codes", np.uint8, (n, self.m))
        norms = check_array(arrays, "pq_sq_norms", np.float32, (n,))
        self._quantizer = check_codebooks(arrays, "pq_codebooks", codes, self.m, self.dim)
        # Copies in memory even if the files are mapped: every search reads some of them. They are
        # small. The large array, the store's, stays on the disk.
        self._codes, self._code_sq_norms = np.array(codes), np.array(norms)

    # --- searching ---------------------------------------------------------------------

    def search(
        self,
        query: ArrayLike,
        k: int,
        *,
        nprobe: int | None = None,
        rerank: int | None = None,
        allowed: RowFilter | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query among its nprobe nearest cells."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError(f"query must have shape (D,), got {query.shape}; use search_batch")
        ids, dists = self.search_batch(
            query[None, :], k, nprobe=nprobe, rerank=rerank, allowed=allowed
        )
        return ids[0], dists[0]

    def search_batch(
        self,
        queries: ArrayLike,
        k: int,
        *,
        nprobe: int | None = None,
        rerank: int | None = None,
        allowed: RowFilter | None = None,
        n_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """As IVFIndex.search_batch. With rerank = 0 the distances are those to the rounded vectors x',
        otherwise those to the vectors in the store."""
        rerank = self.rerank if rerank is None else self._check_rerank(rerank)
        nearest = partial(self._nearest, rerank=rerank)
        return self._search(queries, k, nprobe, allowed, n_threads, nearest, exact=rerank > 0)

    def _nearest(
        self,
        queries: np.ndarray,
        probed: Iterable[np.ndarray],
        lists: Lists,
        k: int,
        rerank: int,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Stages 2 and 3 for every query and its cells."""
        unit = normalize(queries) if self.metric == "cosine" else queries
        tables = self._quantizer.tables(unit, "dot")  # q.r' of every centroid of every piece
        cell_dots = unit @ self._centroids.T  # q.c of every cell
        sizes = np.diff(lists.offsets)
        for i, cells in enumerate(probed):
            rows = lists.rows(cells)
            if lists.places is None:
                codes = joined(self._codes, lists.offsets, cells)
                norms = joined(self._code_sq_norms, lists.offsets, cells)
            else:  # the rows that pass a filter are spread over their cells
                places = joined(lists.places, lists.offsets, cells)
                codes, norms = self._codes[places], self._code_sq_norms[places]
            dots = _table_sums(tables[i : i + 1], codes)
            dots += np.repeat(cell_dots[i, cells], sizes[cells])
            d = distances_from_dots(dots, unit[i : i + 1], norms, self.metric)[0]
            if not rerank:
                best, best_d = topk(d, k)
                yield rows[best], best_d
                continue
            count = max(k, rerank)
            # Which ones, but not their order: sorting 500 took longer than everything before. If
            # several are tied for the last place, NumPy decides which of them is in.
            if count < len(rows):
                rows = rows[np.argpartition(d, count - 1)[:count]]
            # Ascending: ties go to the lower row, and a disk is read from front to back.
            yield self._best_rows(queries[i : i + 1], np.sort(rows), k)


def _encode(
    quantizer: ProductQuantizer,
    X: np.ndarray,
    centroids: np.ndarray,
    labels: np.ndarray,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """The codes of the residuals of X, and ||x'||^2 of the vectors x' that they stand for."""
    codes = np.empty((len(X), quantizer.m), dtype=np.uint8)
    sq_norms = np.empty(len(X), dtype=np.float32)
    for start in range(0, len(X), _ENCODE_ROWS):
        block = slice(start, start + _ENCODE_ROWS)
        base = centroids[labels[block]]
        codes[block] = quantizer.encode(X[block] - base)
        sq_norms[block] = squared_norms(quantizer.decode(codes[block]) + base)
    if metric == "cosine":  # by which a search divides; see VectorStore._encode for the zero vector
        sq_norms[~X.any(axis=1) | (sq_norms == 0)] = 1
    return codes, sq_norms
