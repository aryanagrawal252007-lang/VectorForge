"""In-memory storage for one collection: a growable float32 matrix plus id <-> row maps."""

import sys
from collections.abc import Mapping
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.metrics import METRICS, normalize, squared_norms
from vectorforge.persistence import check_array
from vectorforge.quantize import LEVELS, PQSettings, ProductQuantizer, ScalarQuantizer

STORAGES = ("float32", "int8", "pq", "none")  # how a store keeps its vectors
_DECODE_ROWS = 8192  # codes decoded at a time, so that the temporary floats stay small
TOMBSTONE = -1  # the id of a deleted row; users cannot take it, because -1 means "no result"


class RowFilter(NamedTuple):
    """The rows a search may return, made once by `allow` and used for any number of searches.

    Both forms, because each index needs another one: a graph walk asks "may this row be
    returned?" (mask), brute force wants a list of what to score (rows).

    Row numbers mean something else after a delete, an insert or a compaction. `state` is the
    store's state when the filter was made, so that using an old filter is an error and not a
    wrong answer.
    """

    mask: np.ndarray  # (N,) bool, never True for a dead row
    rows: np.ndarray  # the same rows as numbers, ascending int64
    state: object
    lists: Any = None  # IVFIndex adds its inverted lists of these rows


def _resized(old: np.ndarray, capacity: int, size: int) -> np.ndarray:
    """New array with room for `capacity` rows, holding a copy of the first `size` rows."""
    new = np.empty((capacity, *old.shape[1:]), dtype=old.dtype)
    new[:size] = old[:size]
    return new


def _check_ids(ids: ArrayLike) -> np.ndarray:
    """The ids as int64, after checking that they are integers, not negative and all different."""
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError(f"ids must be a 1-D list, got shape {ids.shape}")
    if ids.size == 0:
        ids = ids.astype(np.int64)  # an empty list has no integer type of its own
    if ids.dtype.kind not in "iu":  # i = signed int, u = unsigned int
        raise ValueError(f"ids must be integers, got dtype {ids.dtype}")
    ids = ids.astype(np.int64, copy=False)
    if (ids < 0).any():
        raise ValueError("ids must be non-negative (-1 is reserved for 'no result')")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("the same id appears more than once in this batch")
    return ids


def check_codebooks(
    arrays: Mapping[str, np.ndarray], name: str, codes: np.ndarray, m: int, dim: int
) -> ProductQuantizer:
    """The quantizer whose centroids were saved as `name`, after checking that it fits the codes."""
    quantizer = ProductQuantizer(arrays[name])  # checks that there are 1 to 256 centroids
    check_array(arrays, name, np.float32, (m, quantizer.k, dim // m))
    # A code without a centroid would make a search read outside its tables. With 256 centroids
    # every byte has one, so the codes need not be read.
    if quantizer.k < LEVELS and len(codes) and codes.max() >= quantizer.k:
        file = name.replace("codebooks", "codes")
        raise ValueError(f"{file}.npy holds the number of a centroid that does not exist")
    return quantizer


def check_searchable(storage: str) -> None:
    """For the indexes that search what the store keeps: they cannot work with nothing."""
    if storage == "none":
        raise ValueError("storage 'none' keeps no vectors; only IVFPQIndex can search without them")


def _read_only(view: np.ndarray) -> np.ndarray:
    """Mark a view as read-only, so callers cannot change stored data by accident."""
    view.flags.writeable = False
    return view


class VectorStore:
    """All vectors of one collection, side by side in one contiguous (N, D) float32 matrix.

    Why one matrix: every search is a BLAS matrix multiply over all rows (see metrics.py),
    which needs the vectors next to each other in memory. A Python list of arrays would have
    to be stacked into a matrix (an O(ND) copy) on every query.

    Growth: NumPy arrays cannot grow in place. When the matrix is full its capacity doubles
    (one copy), so N inserts cost fewer than 2N row copies: amortised O(1) per insert.
    Copying everything on every insert (np.vstack) would cost about N^2 / 2 copies.

    Ids: users choose non-negative integer ids; rows are positions in the matrix. Two maps
    connect them (`id_to_row` dict, `row_to_id` int64 array), so rows can move later
    (deletes and compaction) without changing anyone's ids. -1 is reserved for "no result".

    Deleting leaves a tombstone: the row stays where it is and its id becomes -1. Closing the
    gap at once would move every later row, and with them the row numbers that IVF lists and
    HNSW graphs are made of. `compact` closes all gaps together. So `vectors`, `sq_norms` and
    `row_to_id` can hold dead rows, and whoever searches them has to leave those out.

    Per metric: "cosine" stores vectors normalised to length 1 (cosine search becomes a dot
    product); every metric stores ||x||^2 per row so L2 search can skip computing it.

    storage="int8" keeps one byte per number instead of four: the matrix then holds codes (uint8),
    and the numbers they stand for are slightly rounded (ScalarQuantizer). The original vectors
    are not kept, and sq_norms are the norms of the rounded ones, so that a distance is exactly the
    distance to what is stored. The levels come from the first batch, which therefore has to be
    added with train=True and should be typical for all the others.

    storage="pq" keeps one byte per piece of a vector, so m bytes instead of 4 x D
    (ProductQuantizer; `pq` has its settings). Everything said about int8 holds for it too. It is
    internal: PQIndex uses it, and all other indexes refuse it (DESIGN.md, step 26).

    storage="none" keeps the ids and lengths but not the vectors: the matrix has no columns. It is for
    IVFPQIndex, which has its own codes, when nothing is to be re-ranked (step 27).

    For cosine, int8 leaves lengths between about 0.996 and 1.004 (PQ: 0.7 and 1), which would
    count as similarity. So a code stands for the decoded vector scaled back to length 1, and searches divide
    by the length in sq_norms (E14, clustered data: recall 0.97 instead of 0.95).

    Complexity:
        add                O(D) amortised; O(ND) on the occasional resize
        add_batch of B     O(BD) amortised
        delete of B        O(B + tombstones)
        compact            O(ND)
        row_of, `in`       O(1) on average (hash table)
        memory             capacity x D x 4 B (int8: x D x 1 B, pq: x m x 1 B), and up to 2x
                           as many rows as are stored
                           + 12 B per row (int64 id, float32 norm)
                           + ~95-115 B per id for the dict (measured with tracemalloc)
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        initial_capacity: int = 1024,
        *,
        storage: str = "float32",
        pq: PQSettings | None = None,
    ) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int | np.integer) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}, expected one of {METRICS}")
        if initial_capacity < 1:
            raise ValueError(f"initial_capacity must be at least 1, got {initial_capacity}")
        if storage not in STORAGES:
            raise ValueError(f"unknown storage {storage!r}, expected one of {STORAGES}")
        if (storage == "pq") != (pq is not None):
            raise ValueError("storage 'pq' needs its settings, which only PQIndex has: use PQIndex")
        self._dim = int(dim)
        self._metric = metric
        self._storage = storage
        self._pq = pq
        self._quantizer: ScalarQuantizer | ProductQuantizer | None = None  # once trained
        self._size = 0  # rows in use, dead ones too; rows [size:capacity] are spare room
        # np.empty does not fill the memory: only rows [:size] are ever read.
        kind = np.float32 if storage in ("float32", "none") else np.uint8
        self._data = np.empty((initial_capacity, self._width), dtype=kind)
        self._sq_norms = np.empty(initial_capacity, dtype=np.float32)
        self._row_to_id = np.empty(initial_capacity, dtype=np.int64)
        self._id_to_row: dict[int, int] = {}  # live vectors only
        self._dead_rows = np.empty(0, dtype=np.int64)
        self._state = object()  # replaced by every change; see RowFilter

    # --- read-only information -----------------------------------------------------

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def storage(self) -> str:
        """How the vectors are kept: "float32", "int8", "pq" or "none"."""
        return self._storage

    @property
    def quantizer(self) -> ScalarQuantizer | ProductQuantizer | None:
        """What the codes mean. None for float32, and before the first batch."""
        return self._quantizer

    @property
    def pq(self) -> PQSettings | None:
        """The settings of storage "pq", None for the others."""
        return self._pq

    @property
    def _width(self) -> int:
        """Columns of the matrix: one per number of a vector, for PQ one per piece, or none."""
        if self._storage == "none":
            return 0
        return self._dim if self._pq is None else self._pq.m

    def empty(self) -> Self:
        """A new store with the same settings and nothing in it, for an index to build into."""
        return type(self)(self._dim, self._metric, storage=self._storage, pq=self._pq)

    @property
    def capacity(self) -> int:
        return len(self._data)

    @property
    def vectors(self) -> np.ndarray:
        """The stored vectors, (N, D) float32: a read-only view, not a copy.

        Ask for it again after inserting: a resize moves the data to a new array.
        For codes it is a new array with all of them decoded, many times the memory of the codes.
        So searches use `data` or `take` instead.
        """
        if self._storage != "float32":
            return _read_only(self.take(np.arange(self._size)))
        return self.data

    @property
    def data(self) -> np.ndarray:
        """The matrix as it is kept, a read-only view: float32 vectors, or uint8 codes."""
        return _read_only(self._data[: self._size])

    def take(self, rows: ArrayLike) -> np.ndarray:
        """The vectors in these rows as a new float32 array, decoded if they are codes."""
        if self._storage == "none":
            raise RuntimeError("the vectors were not kept (storage 'none')")
        data = self._data[rows]
        if self._quantizer is None:
            return data
        vectors = self._quantizer.decode(data)
        if self._metric == "cosine":
            vectors /= np.sqrt(self._sq_norms[rows])[:, None]
        return vectors

    @property
    def sq_norms(self) -> np.ndarray:
        """||x||^2 of every stored row, (N,) float32 (pass as x_sq_norms for L2 search). For codes of
        the decoded row; for cosine that is not exactly 1, and similarities are divided by it."""
        return _read_only(self._sq_norms[: self._size])

    @property
    def row_to_id(self) -> np.ndarray:
        """User id of every row, (N,) int64: `row_to_id[rows]` turns search results into ids.
        -1 marks a dead row."""
        return _read_only(self._row_to_id[: self._size])

    @property
    def n_rows(self) -> int:
        """Rows in use, live and dead. `len(store)` counts the live ones only."""
        return self._size

    @property
    def dead_rows(self) -> np.ndarray:
        """The rows whose vector was deleted, in the order of deletion."""
        return _read_only(self._dead_rows[:])

    @property
    def dead_fraction(self) -> float:
        """Share of the rows that are dead (0 for an empty store)."""
        return len(self._dead_rows) / self._size if self._size else 0.0

    @property
    def nbytes(self) -> int:
        """Memory held, in bytes: the three arrays at full capacity (spare rows are allocated
        too) plus the id -> row dict, estimated as its hash table (sys.getsizeof) and two int
        objects per entry (key and value, 32 B each once Python's allocator rounds 28 B up).
        The estimate matched tracemalloc to within 1% at 10K, 100K and 1M ids.
        """
        arrays = self._data.nbytes + self._sq_norms.nbytes + self._row_to_id.nbytes
        if self._quantizer is not None:
            arrays += self._quantizer.nbytes
        return arrays + sys.getsizeof(self._id_to_row) + 64 * len(self._id_to_row)

    def __len__(self) -> int:
        """Number of live vectors."""
        return len(self._id_to_row)

    def __contains__(self, vector_id: object) -> bool:
        return vector_id in self._id_to_row

    def __repr__(self) -> str:
        return (
            f"VectorStore(dim={self._dim}, metric={self._metric!r}, storage={self._storage!r}, "
            f"size={len(self)}, capacity={self.capacity})"
        )

    # --- inserting -------------------------------------------------------------------

    def _validate(self, ids: ArrayLike, vectors: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Check a whole batch before anything is written, so a batch goes in completely
        or not at all (atomic): a bad id at position 500 cannot leave 499 vectors behind.

        Returns the ids as int64 and the vectors as float32, shape (B, D).
        """
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self._dim:
            raise ValueError(f"vectors must have shape (B, {self._dim}), got {vectors.shape}")
        ids = np.asarray(ids)
        if ids.ndim != 1 or len(ids) != len(vectors):
            raise ValueError(f"need one id per vector: ids {ids.shape}, vectors {vectors.shape}")
        ids = _check_ids(ids)
        taken = [i for i in ids.tolist() if i in self._id_to_row]
        if taken:
            raise ValueError(f"ids already in the store: {taken[:5]}")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or infinity")
        return ids, vectors

    def add_batch(self, ids: ArrayLike, vectors: ArrayLike, *, train: bool = False) -> np.ndarray:
        """Insert B vectors with their ids; return the rows they were stored in.

        All-or-nothing: every check runs before anything is written. O(BD) amortised.

        `train` is for codes: learn from this batch what they mean (int8: the range of every
        dimension, pq: the centroids). An index does so in its `build`. Learning from whatever comes
        first would be a trap: after a single vector, all later ones would be rounded to it.
        """
        ids, vectors = self._validate(ids, vectors)
        if self._metric == "cosine":
            vectors = normalize(vectors)  # a new array: the caller's data is not changed
        sq_norms = None
        if self._storage == "none":
            vectors, sq_norms = vectors[:, :0], squared_norms(vectors)
        elif self._storage != "float32" and len(vectors):
            if train and self._size == 0:
                if self._pq is None:
                    self._quantizer = ScalarQuantizer.train(vectors)
                else:
                    self._quantizer = ProductQuantizer.train(vectors, self._pq)
            if self._quantizer is None:
                raise RuntimeError(
                    f"{self._storage} storage has to learn from typical vectors before any can be "
                    "added: call build(ids, vectors) first"
                )
            vectors, sq_norms = self._encode(vectors)
        start, end = self._size, self._size + len(ids)
        if end > self.capacity:
            self._grow(end)
        self._data[start:end] = vectors
        self._sq_norms[start:end] = squared_norms(vectors) if sq_norms is None else sq_norms
        self._row_to_id[start:end] = ids
        self._id_to_row.update(zip(ids.tolist(), range(start, end), strict=True))
        self._size = end
        self._state = object()
        return np.arange(start, end)

    def _encode(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The codes of these vectors, and ||y||^2 of the decoded codes."""
        codes = self._quantizer.encode(vectors)
        sq_norms = np.empty(len(codes), dtype=np.float32)
        for i in range(0, len(codes), _DECODE_ROWS):
            sq_norms[i : i + _DECODE_ROWS] = squared_norms(
                self._quantizer.decode(codes[i : i + _DECODE_ROWS])
            )
        if self._metric == "cosine":  # by which a search divides
            # A zero vector has no direction, but its rounded one may have some. Unscaled it stays
            # tiny, and so does its similarity to everything.
            sq_norms[~vectors.any(axis=1) | (sq_norms == 0)] = 1
        return codes, sq_norms

    def add(self, vector_id: int, vector: ArrayLike) -> int:
        """Insert one vector; return its row. Same checks and code path as add_batch."""
        return int(self.add_batch([vector_id], [vector])[0])

    def _grow(self, min_capacity: int) -> None:
        """Move to bigger arrays: double the capacity, or more if one batch needs more.

        Doubling keeps the total copying under 2N rows (amortised O(1) per insert). Growing
        straight to `min_capacity` means one big batch allocates exactly what it needs.
        """
        new_capacity = max(2 * self.capacity, min_capacity)
        self._data = _resized(self._data, new_capacity, self._size)
        self._sq_norms = _resized(self._sq_norms, new_capacity, self._size)
        self._row_to_id = _resized(self._row_to_id, new_capacity, self._size)

    # --- deleting ------------------------------------------------------------------------

    def delete(self, ids: ArrayLike) -> np.ndarray:
        """Delete the vectors with these ids; return the rows they were in.

        All-or-nothing, like add_batch: an unknown id raises ValueError and nothing is deleted.
        The rows become tombstones: only their ids are overwritten. The numbers of a deleted
        vector stay in memory, and in every file saved from here, until `compact`. A deleted id
        is free again; adding it uses a new row.
        """
        ids = _check_ids(ids).tolist()
        unknown = [i for i in ids if i not in self._id_to_row]
        if unknown:
            raise ValueError(f"ids not in the store: {unknown[:5]}")
        rows = np.array([self._id_to_row.pop(i) for i in ids], dtype=np.int64)
        self._row_to_id[rows] = TOMBSTONE
        self._dead_rows = np.concatenate([self._dead_rows, rows])
        self._state = object()
        return rows

    def compact(self) -> np.ndarray:
        """Move the live rows together, in the same order, into new arrays without spare room.

        Returns the old numbers of the rows kept: what is now row i was row kept[i]. Whoever
        stores row numbers must translate them. Example: ids [10, -1, 12, 13] become
        [10, 12, 13] and kept is [0, 2, 3]. O(ND), and both copies exist for a moment.
        """
        kept = np.flatnonzero(self.row_to_id != TOMBSTONE)
        self._data = self._data[kept]
        self._sq_norms = self._sq_norms[kept]
        self._row_to_id = self._row_to_id[kept]
        self._id_to_row = {vector_id: row for row, vector_id in enumerate(self._row_to_id.tolist())}
        self._size = len(kept)
        self._dead_rows = np.empty(0, dtype=np.int64)
        self._state = object()
        return kept

    # --- saving and loading ------------------------------------------------------------

    def saved_header(self) -> dict[str, Any]:
        """What a saved index's header says about its store: `count` live vectors in `rows`
        rows. Version 1 of the format had no tombstones and no `rows`, and files from before int8
        have no `storage`."""
        header = {
            "dim": self._dim,
            "metric": self._metric,
            "storage": self._storage,
            "count": len(self),
            "rows": self._size,
        }
        return header if self._pq is None else header | {"pq": self._pq._asdict()}

    def saved_arrays(self) -> dict[str, np.ndarray]:
        """The arrays to save, by file name: only the rows in use, dead ones too, as views.

        The norms could be computed again, but that means reading every vector, which is what
        a memory-mapped load avoids. The id -> row dict is made again from the ids.

        Codes come with what they mean: the levels (int8) or the centroids (pq). Those are missing
        if there was no vector yet.
        """
        others = {"sq_norms": self.sq_norms, "ids": self.row_to_id}
        if self._storage == "none":
            return others
        if self._storage == "float32":
            return {"vectors": self.data, **others}
        if isinstance(self._quantizer, ProductQuantizer):
            others |= {"codebooks": self._quantizer.codebooks}
        elif self._quantizer is not None:
            others |= {"code_low": self._quantizer.low, "code_step": self._quantizer.step}
        return {"codes": self.data, **others}

    @classmethod
    def from_saved(cls, header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> Self:
        """The store that saved_header and saved_arrays described, on top of the given arrays.

        The vectors are used exactly as saved. For cosine they were normalised when they were
        inserted; doing it again would change last digits, and with them the results. They are
        not even looked at (no NaN check), because that would read a mapped file in full.
        Checked: types, shapes, that the ids are unique, and the number of tombstones. Raises
        ValueError or KeyError. O(N), for the dict; no array is copied.

        There is no spare room (capacity = N), so the first add moves everything to new arrays
        in memory, twice as big: all the vectors of a memory-mapped file too.
        """
        storage = header.get("storage", "float32")
        pq = PQSettings(**header["pq"]) if storage == "pq" else None
        store = cls(header["dim"], header["metric"], initial_capacity=1, storage=storage, pq=pq)
        n = header.get("rows", header["count"])
        if storage == "float32":
            store._data = check_array(arrays, "vectors", np.float32, (n, store.dim))
        elif storage == "none":
            store._data = np.empty((n, 0), dtype=np.float32)
        else:
            store._data = check_array(arrays, "codes", np.uint8, (n, store._width))
            if pq is not None and (n or "codebooks" in arrays):
                store._quantizer = check_codebooks(
                    arrays, "codebooks", store._data, pq.m, store.dim
                )
            elif pq is None and (n or "code_low" in arrays):  # otherwise nothing was ever stored
                store._quantizer = ScalarQuantizer(
                    check_array(arrays, "code_low", np.float32, (store.dim,)),
                    check_array(arrays, "code_step", np.float32, (store.dim,)),
                )
        store._sq_norms = check_array(arrays, "sq_norms", np.float32, (n,))
        store._row_to_id = check_array(arrays, "ids", np.int64, (n,))
        ids = store._row_to_id
        store._size = len(ids)
        store._dead_rows = np.flatnonzero(ids == TOMBSTONE)
        store._id_to_row = {i: row for row, i in enumerate(ids.tolist()) if i != TOMBSTONE}
        if len(ids) and ids.min() < TOMBSTONE:
            raise ValueError("ids.npy holds a negative id")
        if len(store) + len(store._dead_rows) != len(ids):
            raise ValueError("ids.npy holds the same id more than once")
        if len(store) != header["count"]:
            raise ValueError(f"ids.npy holds {len(store)} live ids, expected {header['count']}")
        return store

    # --- filtering -------------------------------------------------------------------

    @property
    def state(self) -> object:
        """A new object after every change, so `a is b` tells whether anything happened."""
        return self._state

    def allow(self, ids: ArrayLike) -> RowFilter:
        """The filter that lets only these ids through. Ids that are not stored are ignored.

        O(N) when the ids lie in a range of up to a few times N, because np.isin then uses a
        table; otherwise it sorts. ~0.3 ms for N = 100K.
        """
        ids = np.asarray(ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError(f"ids must be a 1-D list of integers, got {ids.dtype} {ids.shape}")
        # A dead row's id is -1: without the second test, -1 in `ids` would let dead rows pass.
        mask = np.isin(self.row_to_id, ids.astype(np.int64)) & (self.row_to_id != TOMBSTONE)
        return RowFilter(_read_only(mask), _read_only(np.flatnonzero(mask)), self._state)

    # --- looking up ------------------------------------------------------------------

    def row_of(self, vector_id: int) -> int:
        """Row where `vector_id` is stored. O(1) on average. KeyError if it is not stored."""
        try:
            return self._id_to_row[vector_id]
        except KeyError:
            raise KeyError(f"id {vector_id} is not in the store") from None

    def get(self, vector_id: int) -> np.ndarray:
        """A copy of the stored vector (unit length for a cosine store, rounded for int8). KeyError
        if missing."""
        return self.take([self.row_of(vector_id)])[0]
