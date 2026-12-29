"""IVFIndex: an inverted file index. k-means splits the vectors into cells; a search scans
only the cells whose centroids are nearest to the query."""

import math
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import CHUNK_QUERIES, MISSING_ID, Index
from vectorforge.indexes.flat import scan, store_distances
from vectorforge.indexes.kmeans import chunk_rows, kmeans
from vectorforge.metrics import normalize, squared_norms
from vectorforge.persistence import check_array, load_folder, rebuilding, save_folder
from vectorforge.store import RowFilter, VectorStore, check_searchable
from vectorforge.threads import check_threads, run_chunks
from vectorforge.topk import topk

TRAIN_POINTS_PER_CELL = 256  # FAISS's max_points_per_centroid; E4: a sample costs < 1% inertia


def _check_count(name: str, value: object, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


class Lists(NamedTuple):
    """The inverted lists of all rows, or of the rows that pass a filter."""

    order: np.ndarray  # rows sorted by cell, ascending inside a cell
    offsets: np.ndarray  # (nlist + 1,) cell c is order[offsets[c] : offsets[c + 1]]
    empty: np.ndarray  # the cells without rows
    places: np.ndarray | None = None  # with a filter: where these rows are in the full `order`

    def rows(self, cells: np.ndarray) -> np.ndarray:
        """The rows of these cells, one cell after the other."""
        return joined(self.order, self.offsets, cells)


class Trained(NamedTuple):
    """What a build made, before the index takes it over."""

    store: VectorStore
    X: np.ndarray  # (N, D) float32: the vectors as they were given, of length 1 for cosine
    centroids: np.ndarray
    c_sq_norms: np.ndarray
    labels: np.ndarray


# (queries, for each of them the cells to scan, the lists, k) -> for each its best rows, distances
Nearest = Callable[
    [np.ndarray, Iterable[np.ndarray], Lists, int], Iterator[tuple[np.ndarray, np.ndarray]]
]


def joined(sorted_by_cell: np.ndarray, offsets: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The parts of an array in cell order that belong to these cells, in one new array."""
    return np.concatenate([sorted_by_cell[offsets[c] : offsets[c + 1]] for c in cells.tolist()])


def _lists(order: np.ndarray, sizes: np.ndarray) -> Lists:
    return Lists(order, np.concatenate([[0], np.cumsum(sizes)]), np.flatnonzero(sizes == 0))


class IVFIndex(Index):
    """Inverted file index: nlist cells from k-means, search the nprobe nearest cells exactly.

    Build: k-means (step 12) finds nlist centroids; every vector goes into the cell of its
    nearest centroid (its Voronoi cell). Search: rank the nlist centroids against the query,
    then compute exact distances only to the vectors in the nprobe best cells. A true
    neighbour just across a cell border is missed unless its cell is probed too: nprobe
    trades recall for speed, and nprobe = nlist scans everything (= FlatIndex, ties included).

    Cells per metric, always by the same distance that search uses to rank the centroids:
      l2      k-means cells (Voronoi cells in the usual sense)
      cosine  k-means on the unit vectors, centroids normalised, cells by cosine distance
      dot     cells by largest inner product with the centroid, as FAISS does. Not a true
              distance (no triangle inequality), so recall per probe is expected to be lower.

    Inverted lists: rather than nlist separate arrays, one array `order` holds every row
    sorted by cell, and cell c is order[offsets[c] : offsets[c + 1]]. The vectors stay in the
    VectorStore; a search gathers the probed rows (in ascending row order, so ties go to the
    lower row exactly as in FlatIndex) and scores them in one BLAS call.

    `add` puts new vectors into the existing cells without retraining: fine while new data
    looks like the training data; call `build` again when it does not. `delete` takes vectors out
    of the lists, so no search sees them. The cells keep their centroids, but a search skips the
    empty ones: near a deleted group they would use up its nprobe (EXPERIMENTS.md, E10).

    With a filter, `allow` makes lists of the rows that pass, and a search uses those. nprobe
    cells may hold very few of them, and the neighbours that pass are spread over more cells. So
    a search goes on to further cells until it has scanned as many rows as it scans on average
    without a filter: the same work, spent on rows that count. If no more rows than that pass at
    all, it scans every one of them and is exact.

    storage="int8" keeps 1 byte per number instead of 4, as in FlatIndex. The cells are found with
    the vectors as they were given; only the distances inside the cells are to the rounded ones.

    Complexity (N vectors, D dimensions, nlist cells, nprobe probed, m training points):
        build               k-means O(iterations x m x nlist x D) + O(N x nlist x D) assignment
        add of B            O(B x nlist x D) + O(N log N) to rebuild the lists
        delete of B         O(N log N) to rebuild the lists; compact O(ND)
        search              O(nlist x D) to rank cells + O(nprobe x N / nlist x D) to scan them
                            + top-k: ~N / nlist x nprobe distances instead of N
        memory              the store + 16 B per vector (cell label, sorted row) + nlist x D x 4 B
    """

    _type = "ivf"  # what a saved index's header calls it

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        nlist: int | None = None,
        nprobe: int = 8,
        *,
        train_size: int | None = None,
        seed: int = 0,
        storage: str = "float32",
    ) -> None:
        """nlist None: round(sqrt(N)) cells at build time. train_size None: k-means on at
        most 256 points per cell (TRAIN_POINTS_PER_CELL). nprobe can be changed later."""
        check_searchable(storage)
        _check_count("nlist", nlist, allow_none=True)
        _check_count("nprobe", nprobe)
        _check_count("train_size", train_size, allow_none=True)
        self._store = VectorStore(dim, metric, storage=storage)  # also validates all three
        self._requested_nlist = nlist
        self._nprobe = int(nprobe)
        self._train_size = train_size
        self._seed = seed
        self._centroids: np.ndarray | None = None  # (nlist, D), prepared like the store
        self._c_sq_norms = np.empty(0, dtype=np.float32)  # ||c||^2 of every centroid
        self._labels = np.empty(0, dtype=np.int64)  # (N,) cell of every row, -1 if it is dead
        self._lists = _lists(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))

    # --- read-only information -----------------------------------------------------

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
    def is_trained(self) -> bool:
        return self._centroids is not None

    @property
    def nlist(self) -> int | None:
        """Number of cells; before build, the requested number (None = sqrt(N) at build)."""
        return len(self._centroids) if self.is_trained else self._requested_nlist

    @property
    def nprobe(self) -> int:
        """Cells scanned per query (capped at nlist). Change it freely: no rebuild needed."""
        return self._nprobe

    @nprobe.setter
    def nprobe(self, value: int) -> None:
        _check_count("nprobe", value)
        self._nprobe = int(value)

    @property
    def centroids(self) -> np.ndarray:
        """(nlist, D) float32, read-only (unit length for "cosine")."""
        view = self._trained_centroids().view()
        view.flags.writeable = False
        return view

    @property
    def cell_sizes(self) -> np.ndarray:
        """(nlist,) number of vectors in each cell."""
        self._trained_centroids()
        return np.diff(self._lists.offsets)

    def cell_ids(self, cell: int) -> np.ndarray:
        """The user ids of the vectors stored in one cell."""
        self._trained_centroids()
        order, offsets = self._lists.order, self._lists.offsets
        if not 0 <= cell < len(offsets) - 1:
            raise IndexError(f"cell must be in [0, {len(offsets) - 1}), got {cell}")
        return self._store.row_to_id[order[offsets[cell] : offsets[cell + 1]]]

    @property
    def nbytes(self) -> int:
        lists = self._labels.nbytes + self._lists.order.nbytes + self._lists.offsets.nbytes
        cells = 0 if self._centroids is None else self._centroids.nbytes + self._c_sq_norms.nbytes
        return self._store.nbytes + lists + cells

    def _trained_centroids(self) -> np.ndarray:
        if self._centroids is None:
            raise RuntimeError("the index has no cells yet: call build(ids, vectors) first")
        return self._centroids

    # --- building ----------------------------------------------------------------------

    def build(self, ids: ArrayLike, vectors: ArrayLike, *, n_threads: int = 1) -> None:
        """Train the cells on these vectors and fill them. Invalid data keeps the old index.

        `n_threads` threads share the comparisons of vectors with centroids. The cells are the same
        for every number of threads.
        """
        self._take_over(self._train(ids, vectors, n_threads))

    def _train(self, ids: ArrayLike, vectors: ArrayLike, n_threads: int) -> Trained:
        """Everything a build computes. Changes nothing in self."""
        check_threads(n_threads)
        store = self._store.empty()
        rows = store.add_batch(ids, vectors, train=True)  # validates everything
        X, n = self._as_given(store, rows, vectors), len(store)
        if n == 0:
            raise ValueError("IVF needs at least one vector to train its cells")
        nlist = self._requested_nlist or max(1, round(math.sqrt(n)))
        if nlist > n:
            raise ValueError(f"nlist = {nlist} cells need at least {nlist} vectors, got {n}")
        train_size = self._train_size or TRAIN_POINTS_PER_CELL * nlist
        if train_size < nlist:
            raise ValueError(f"train_size must be at least nlist = {nlist}, got {train_size}")

        result = kmeans(
            X, nlist, sample_size=min(train_size, n), seed=self._seed, n_threads=n_threads
        )
        centroids = normalize(result.centroids) if self.metric == "cosine" else result.centroids
        c_sq_norms = squared_norms(centroids)
        if self.metric == "l2":
            labels = result.labels  # k-means already assigned every vector by L2
        else:
            labels = _nearest_cells(X, centroids, c_sq_norms, self.metric, n_threads)
        return Trained(store, X, centroids, c_sq_norms, labels)

    def _take_over(self, new: Trained) -> None:
        """The end of a build: nothing before this changed self, so a failed build changes nothing."""
        self._store, self._centroids, self._c_sq_norms = new.store, new.centroids, new.c_sq_norms
        self._set_lists(new.labels)

    def add(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Put more vectors into the existing cells (no retraining)."""
        self._append(ids, vectors)

    def _append(self, ids: ArrayLike, vectors: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """`add`; returns the vectors as they were given, and their cells."""
        centroids = self._trained_centroids()
        rows = self._store.add_batch(ids, vectors)  # validates; all-or-nothing
        X = self._as_given(self._store, rows, vectors)
        new = _nearest_cells(X, centroids, self._c_sq_norms, self.metric)
        self._set_lists(np.concatenate([self._labels, new]))
        return X, new

    @staticmethod
    def _as_given(store: VectorStore, rows: np.ndarray, vectors: ArrayLike) -> np.ndarray:
        """What was just added in these rows, not rounded, and of length 1 for cosine."""
        if store.storage == "float32":  # it has them already
            return store.vectors if len(rows) == store.n_rows else store.vectors[rows]
        X = np.asarray(vectors, dtype=np.float32)
        return normalize(X) if store.metric == "cosine" else X

    def _set_lists(self, labels: np.ndarray) -> None:
        """Inverted lists from every row's cell: rows sorted by cell, then where each starts.

        Stable sort: inside a cell, rows stay in ascending order. Example: labels [1, 0, 1, 0]
        give order [1, 3, 0, 2] and offsets [0, 2, 4] (cell 0 = rows 1, 3; cell 1 = rows 0, 2).
        Dead rows (label -1) are in no list.
        """
        live = np.flatnonzero(labels >= 0)
        sizes = np.bincount(labels[live], minlength=len(self._centroids))
        self._labels = labels
        self._lists = _lists(live[np.argsort(labels[live], kind="stable")], sizes)

    # --- filtering (see Index.allow) --------------------------------------------------------

    def allow(self, ids: ArrayLike) -> RowFilter:
        """O(N): also takes the rows that pass out of the sorted lists, which stay sorted."""
        allowed = super().allow(ids)
        order = self._lists.order
        sizes = np.bincount(self._labels[allowed.rows], minlength=self.nlist or 0)
        places = np.flatnonzero(allowed.mask[order])
        return allowed._replace(lists=_lists(order[places], sizes)._replace(places=places))

    # --- deleting (see Index.delete and Index.compact) ------------------------------------

    @property
    def dead_fraction(self) -> float:
        return self._store.dead_fraction

    def delete(self, ids: ArrayLike, *, auto_compact: bool = True) -> None:
        rows = self._store.delete(ids)
        if len(rows):
            self._take_out(rows)
        if auto_compact:
            self._compact_if_needed()

    def _take_out(self, rows: np.ndarray) -> None:
        """These rows are dead now."""
        labels = self._labels.copy()
        labels[rows] = -1
        self._set_lists(labels)

    def compact(self) -> None:
        if len(self._store.dead_rows):
            self._keep(self._store.compact())

    def _keep(self, rows: np.ndarray) -> None:
        """The store kept only these rows, in this order."""
        self._set_lists(self._labels[rows])

    # --- saving and loading (see Index.save and Index.load) ------------------------------

    def save(self, path: str | Path, *, metadata: np.ndarray | None = None) -> None:
        """The lists are not saved: _set_lists makes them again from the labels."""
        header = {"type": self._type, **self._store.saved_header(), "params": self._saved_params()}
        arrays = self._store.saved_arrays() | (self._saved_cells() if self.is_trained else {})
        save_folder(path, header, arrays, metadata)

    def _saved_params(self) -> dict[str, Any]:
        """What __init__ needs, apart from dim, metric and storage."""
        return {
            "nlist": self._requested_nlist,
            "nprobe": self._nprobe,
            "train_size": self._train_size,
            "seed": self._seed,
        }

    def _saved_cells(self) -> dict[str, np.ndarray]:
        return {
            "centroids": self._centroids,
            "centroid_sq_norms": self._c_sq_norms,
            "labels": self._labels,
        }

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """O(N log N) with mmap (ids, and sorting the rows by cell), plus O(ND) without."""
        header, arrays = load_folder(path, cls._type, mmap=mmap)
        with rebuilding(path):
            settings = {"storage": header.get("storage", "float32"), **header["params"]}
            index = cls(header["dim"], header["metric"], **settings)
            index._store = VectorStore.from_saved(header, arrays)
            if index._store.n_rows or "centroids" in arrays:  # else it was saved untrained
                index._load_cells(arrays)
        return index

    def _load_cells(self, arrays: dict[str, np.ndarray]) -> None:
        """Check and take over what _saved_cells saved. The store is there already."""
        n, nlist = self._store.n_rows, len(arrays["centroids"])
        centroids = check_array(arrays, "centroids", np.float32, (nlist, self.dim))
        norms = check_array(arrays, "centroid_sq_norms", np.float32, (nlist,))
        labels = check_array(arrays, "labels", np.int64, (n,))
        if nlist < 1 or (n and not -1 <= labels.min() <= labels.max() < nlist):
            raise ValueError(f"labels has a cell that does not exist ({nlist} cells)")
        if not np.array_equal(labels < 0, self._store.row_to_id < 0):
            raise ValueError("labels and ids do not agree on which rows are deleted")
        self._centroids, self._c_sq_norms = centroids, norms
        self._set_lists(labels)

    # --- searching ---------------------------------------------------------------------

    def search(
        self,
        query: ArrayLike,
        k: int,
        *,
        nprobe: int | None = None,
        allowed: RowFilter | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query among its nprobe nearest cells."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError(f"query must have shape (D,), got {query.shape}; use search_batch")
        ids, dists = self.search_batch(query[None, :], k, nprobe=nprobe, allowed=allowed)
        return ids[0], dists[0]

    def search_batch(
        self,
        queries: ArrayLike,
        k: int,
        *,
        nprobe: int | None = None,
        allowed: RowFilter | None = None,
        n_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ids (Q, k) and distances (Q, k), best first, padded with -1 / +inf.

        Ranking the cells is one matrix multiply for a whole chunk of queries (`probe`). Scanning
        is one query at a time, because each query scans its own set of cells.
        """
        return self._search(queries, k, nprobe, allowed, n_threads, self._nearest)

    def _nearest(
        self, queries: np.ndarray, probed: Iterable[np.ndarray], lists: Lists, k: int
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """For each query the k nearest rows in its cells, and their distances."""
        for i, cells in enumerate(probed):
            rows = lists.rows(cells)
            rows.sort()  # ascending rows: ties go to the lower row, as in FlatIndex
            yield self._best_rows(queries[i : i + 1], rows, k)

    def _best_rows(
        self, query: np.ndarray, rows: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k rows whose vectors in the store are nearest to the query (1, D), best first."""
        X, sq_norms = self._store.data[rows], self._store.sq_norms[rows]
        d = store_distances(query, X, sq_norms, self.metric, self._store.quantizer)[0]
        best, best_d = topk(d, k)
        return rows[best], best_d

    def _search(
        self,
        queries: ArrayLike,
        k: int,
        nprobe: int | None,
        allowed: RowFilter | None,
        n_threads: int,
        nearest: Nearest,
        exact: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """search_batch, with the way to choose the best rows of the probed cells as an argument.

        exact: if few rows pass the filter, brute force over the store's vectors may answer.
        """
        queries, nprobe = self._check_queries(queries, nprobe)
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        self._check_filter(allowed)
        ids = np.full((len(queries), k), MISSING_ID, dtype=np.int64)
        dists = np.full((len(queries), k), np.inf, dtype=np.float32)
        if self._centroids is None or k == 0:
            return ids, dists  # nothing stored yet: every slot is padding
        row_to_id = self._store.row_to_id
        lists = self._lists if allowed is None else allowed.lists
        enough = max(k, nprobe * len(self) / len(self._centroids))
        few_pass = allowed is not None and len(allowed.rows) <= enough
        if few_pass and exact:
            return scan(self._store, queries, k, allowed, n_threads)

        def search_chunk(start: int, stop: int) -> None:
            chunk = queries[start:stop]
            if few_pass:
                probed = [np.arange(len(self._centroids))] * len(chunk)
            elif allowed is None:
                probed = self._probe(chunk, nprobe, lists)
            else:
                probed = self._probe_until(chunk, nprobe, lists, enough)
            for i, (rows, d) in enumerate(nearest(chunk, probed, lists, k), start):
                ids[i, : len(rows)] = row_to_id[rows]
                dists[i, : len(rows)] = d

        run_chunks(search_chunk, len(queries), CHUNK_QUERIES, n_threads)
        return ids, dists

    def probe(self, queries: ArrayLike, nprobe: int | None = None) -> np.ndarray:
        """(Q, min(nprobe, nlist)) int64: the cells each query scans, nearest centroid first.

        Exactly the cells `search_batch` scans. Empty cells come after all the others, so that
        nprobe counts cells that hold vectors. With nprobe = nlist it ranks every cell, which
        tells, for every nprobe at once, whether a given vector's cell would be scanned.
        """
        self._trained_centroids()
        return self._probe(*self._check_queries(queries, nprobe), self._lists)

    def _check_queries(self, queries: ArrayLike, nprobe: int | None) -> tuple[np.ndarray, int]:
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (Q, {self.dim}), got {queries.shape}")
        nprobe = self._nprobe if nprobe is None else nprobe
        _check_count("nprobe", nprobe)
        return queries, int(nprobe)

    def _probe_until(
        self, queries: np.ndarray, nprobe: int, lists: Lists, enough: float
    ) -> list[np.ndarray]:
        """Per query: its nearest cells, at least nprobe, and more until they hold `enough` rows."""
        ranked = self._probe(queries, len(self._centroids) - len(lists.empty), lists)
        held = np.cumsum(np.diff(lists.offsets)[ranked], axis=1)
        counts = np.maximum((held < enough).sum(axis=1) + 1, nprobe)
        return [cells[:count] for cells, count in zip(ranked, counts.tolist(), strict=True)]

    def _probe(self, queries: np.ndarray, nprobe: int, lists: Lists) -> np.ndarray:
        """`probe` without the checks: one (chunk, nlist) distance matrix + top-k per chunk.

        The same chunks as in search_batch, so that both rank the cells by the same numbers.
        """
        count = min(nprobe, len(self._centroids))
        probed = np.empty((len(queries), count), dtype=np.int64)

        def rank_chunk(start: int, stop: int) -> None:
            d = store_distances(
                queries[start:stop], self._centroids, self._c_sq_norms, self.metric
            )
            if len(lists.empty):
                d[:, lists.empty] = np.inf  # ranked last: a probe there finds nothing
            probed[start:stop] = topk(d, count)[0]

        run_chunks(rank_chunk, len(queries), CHUNK_QUERIES)
        return probed


def _nearest_cells(
    X: np.ndarray, centroids: np.ndarray, c_sq_norms: np.ndarray, metric: str, n_threads: int = 1
) -> np.ndarray:
    """Cell of every row: the centroid with the smallest distance (ties: lower cell)."""
    labels = np.empty(len(X), dtype=np.int64)

    def label_chunk(start: int, stop: int) -> None:
        d = store_distances(X[start:stop], centroids, c_sq_norms, metric)
        labels[start:stop] = d.argmin(axis=1)

    run_chunks(label_chunk, len(X), chunk_rows(len(centroids)), n_threads)
    return labels
