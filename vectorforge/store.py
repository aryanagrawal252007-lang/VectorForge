"""In-memory storage for one collection: a growable float32 matrix plus id <-> row maps."""

import sys
from collections.abc import Mapping
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.metrics import METRICS, normalize, squared_norms
from vectorforge.persistence import check_array


def _resized(old: np.ndarray, capacity: int, size: int) -> np.ndarray:
    """New array with room for `capacity` rows, holding a copy of the first `size` rows."""
    new = np.empty((capacity, *old.shape[1:]), dtype=old.dtype)
    new[:size] = old[:size]
    return new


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

    Per metric: "cosine" stores vectors normalised to length 1 (cosine search becomes a dot
    product); every metric stores ||x||^2 per row so L2 search can skip computing it.

    Complexity:
        add                O(D) amortised; O(ND) on the occasional resize
        add_batch of B     O(BD) amortised
        row_of, `in`       O(1) on average (hash table)
        memory             capacity x D x 4 B (up to 2x the rows actually stored)
                           + 12 B per row (int64 id, float32 norm)
                           + ~95-115 B per id for the dict (measured with tracemalloc)
    """

    def __init__(self, dim: int, metric: str = "l2", initial_capacity: int = 1024) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int | np.integer) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}, expected one of {METRICS}")
        if initial_capacity < 1:
            raise ValueError(f"initial_capacity must be at least 1, got {initial_capacity}")
        self._dim = int(dim)
        self._metric = metric
        self._size = 0  # rows in use; rows [size:capacity] are spare room
        # np.empty does not fill the memory: only rows [:size] are ever read.
        self._data = np.empty((initial_capacity, self._dim), dtype=np.float32)
        self._sq_norms = np.empty(initial_capacity, dtype=np.float32)
        self._row_to_id = np.empty(initial_capacity, dtype=np.int64)
        self._id_to_row: dict[int, int] = {}

    # --- read-only information -----------------------------------------------------

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def metric(self) -> str:
        return self._metric

    @property
    def capacity(self) -> int:
        return len(self._data)

    @property
    def vectors(self) -> np.ndarray:
        """The stored vectors, (N, D) float32: a read-only view, not a copy.

        Ask for it again after inserting: a resize moves the data to a new array.
        """
        return _read_only(self._data[: self._size])

    @property
    def sq_norms(self) -> np.ndarray:
        """||x||^2 of every stored row, (N,) float32 (pass as x_sq_norms for L2 search)."""
        return _read_only(self._sq_norms[: self._size])

    @property
    def row_to_id(self) -> np.ndarray:
        """User id of every row, (N,) int64: `row_to_id[rows]` turns search results into ids."""
        return _read_only(self._row_to_id[: self._size])

    @property
    def nbytes(self) -> int:
        """Memory held, in bytes: the three arrays at full capacity (spare rows are allocated
        too) plus the id -> row dict, estimated as its hash table (sys.getsizeof) and two int
        objects per entry (key and value, 32 B each once Python's allocator rounds 28 B up).
        The estimate matched tracemalloc to within 1% at 10K, 100K and 1M ids.
        """
        arrays = self._data.nbytes + self._sq_norms.nbytes + self._row_to_id.nbytes
        return arrays + sys.getsizeof(self._id_to_row) + 64 * len(self._id_to_row)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, vector_id: object) -> bool:
        return vector_id in self._id_to_row

    def __repr__(self) -> str:
        return (
            f"VectorStore(dim={self._dim}, metric={self._metric!r}, "
            f"size={self._size}, capacity={self.capacity})"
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
        if ids.size == 0:
            ids = ids.astype(np.int64)  # an empty list has no integer type of its own
        if ids.ndim != 1 or len(ids) != len(vectors):
            raise ValueError(f"need one id per vector: ids {ids.shape}, vectors {vectors.shape}")
        if ids.dtype.kind not in "iu":  # i = signed int, u = unsigned int
            raise ValueError(f"ids must be integers, got dtype {ids.dtype}")
        ids = ids.astype(np.int64, copy=False)
        if (ids < 0).any():
            raise ValueError("ids must be non-negative (-1 is reserved for 'no result')")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("the same id appears more than once in this batch")
        taken = [i for i in ids.tolist() if i in self._id_to_row]
        if taken:
            raise ValueError(f"ids already in the store: {taken[:5]}")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or infinity")
        return ids, vectors

    def add_batch(self, ids: ArrayLike, vectors: ArrayLike) -> np.ndarray:
        """Insert B vectors with their ids; return the rows they were stored in.

        All-or-nothing: every check runs before anything is written. O(BD) amortised.
        """
        ids, vectors = self._validate(ids, vectors)
        if self._metric == "cosine":
            vectors = normalize(vectors)  # a new array: the caller's data is not changed
        start, end = self._size, self._size + len(ids)
        if end > self.capacity:
            self._grow(end)
        self._data[start:end] = vectors
        self._sq_norms[start:end] = squared_norms(vectors)
        self._row_to_id[start:end] = ids
        self._id_to_row.update(zip(ids.tolist(), range(start, end), strict=True))
        self._size = end
        return np.arange(start, end)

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

    # --- saving and loading ------------------------------------------------------------

    def saved_header(self) -> dict[str, Any]:
        """What a saved index's header says about its store."""
        return {"dim": self._dim, "metric": self._metric, "count": self._size}

    def saved_arrays(self) -> dict[str, np.ndarray]:
        """The arrays to save, by file name: only the rows in use, as views.

        The norms could be computed again, but that means reading every vector, which is what
        a memory-mapped load avoids. The id -> row dict is made again from the ids.
        """
        return {"vectors": self.vectors, "sq_norms": self.sq_norms, "ids": self.row_to_id}

    @classmethod
    def from_saved(cls, header: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> Self:
        """The store that saved_header and saved_arrays described, on top of the given arrays.

        The vectors are used exactly as saved. For cosine they were normalised when they were
        inserted; doing it again would change last digits, and with them the results. They are
        not even looked at (no NaN check), because that would read a mapped file in full.
        Checked: types, shapes, and that the ids are unique and not negative. Raises ValueError
        or KeyError. O(N), for the dict; no array is copied.

        There is no spare room (capacity = N), so the first add moves everything to new arrays
        in memory, twice as big: all the vectors of a memory-mapped file too.
        """
        store = cls(header["dim"], header["metric"], initial_capacity=1)
        n = header["count"]
        store._data = check_array(arrays, "vectors", np.float32, (n, store.dim))
        store._sq_norms = check_array(arrays, "sq_norms", np.float32, (n,))
        store._row_to_id = check_array(arrays, "ids", np.int64, (n,))
        ids = store._row_to_id.tolist()
        store._id_to_row = {vector_id: row for row, vector_id in enumerate(ids)}
        if len(store._id_to_row) != len(ids):
            raise ValueError("ids.npy holds the same id more than once")
        if ids and min(ids) < 0:
            raise ValueError("ids.npy holds a negative id")
        store._size = len(ids)
        return store

    # --- looking up ------------------------------------------------------------------

    def row_of(self, vector_id: int) -> int:
        """Row where `vector_id` is stored. O(1) on average. KeyError if it is not stored."""
        try:
            return self._id_to_row[vector_id]
        except KeyError:
            raise KeyError(f"id {vector_id} is not in the store") from None

    def get(self, vector_id: int) -> np.ndarray:
        """A copy of the stored vector (unit length for a cosine store). KeyError if missing."""
        return self._data[self.row_of(vector_id)].copy()
