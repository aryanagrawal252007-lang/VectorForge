"""LSHIndex: locality-sensitive hashing with random hyperplanes. Vectors that point in similar
directions tend to get the same code; a search scores only the vectors that share a code with it."""

from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import CHUNK_QUERIES, MISSING_ID, Index
from vectorforge.indexes.flat import scan, store_distances
from vectorforge.metrics import normalize
from vectorforge.persistence import check_array, load_folder, rebuilding, save_folder
from vectorforge.store import RowFilter, VectorStore
from vectorforge.threads import run_chunks
from vectorforge.topk import topk

# A key is one uint32: the table's number in the highest bits, then the code in this table.
MAX_BITS, MAX_TABLES = 24, 256
_HASH_ROWS = 2_048  # vectors hashed at a time: with 32 x 20 planes, 5 MB of distances


def _check_count(name: str, value: object, most: int | None = None) -> int:
    whole = isinstance(value, int | np.integer) and not isinstance(value, bool)
    if not whole or value < 1 or (most is not None and value > most):
        limit = "a positive integer" if most is None else f"an integer from 1 to {most}"
        raise ValueError(f"{name} must be {limit}, got {value!r}")
    return int(value)


def hit_probability(theta: ArrayLike, n_bits: int, n_tables: int) -> np.ndarray:
    """The chance that two vectors `theta` radians apart share a bucket in at least one table.

    One random plane through the origin separates them only if it passes through the angle between
    them, so they get the same bit with p = 1 - theta / pi. All bits of a code agree with p^b, and
    at least one of L independent tables has them together with 1 - (1 - p^b)^L. Example, 8 bits and
    4 tables: 0.99 for vectors 8 degrees apart, 0.016 for 90 degrees.

    It holds on average over random planes, and for n_probes = 1. For the recall of many neighbours,
    average the results for each one's own angle, not the angles: with 16 bits and 1 table,
    neighbours at 10 and 60 degrees are found with 0.40 and 0.002, so 0.20 on average, while the
    formula for the average angle, 35 degrees, says 0.03.
    """
    p = 1 - np.asarray(theta, dtype=np.float64) / np.pi
    return 1 - (1 - p**n_bits) ** n_tables


class _Hasher:
    """L x b random planes, and the keys they give to vectors."""

    def __init__(self, dim: int, n_tables: int, n_bits: int, seed: int) -> None:
        """Normal numbers, because they favour no direction (numbers from -1 to 1 would favour
        the corners of the cube). Unit length does not change on which side of a plane a vector
        lies, and makes the dot product its distance from the plane, which multi-probe compares.
        """
        self.n_tables, self.n_bits = n_tables, n_bits
        rng = np.random.default_rng(seed)
        self.planes = normalize(rng.standard_normal((n_tables * n_bits, dim), dtype=np.float32))
        self.centre = np.zeros(dim, dtype=np.float32)
        self.bit_values = np.uint32(1) << np.arange(n_bits, dtype=np.uint32)  # 1, 2, 4, ...
        self.table_values = np.arange(n_tables, dtype=np.uint32) << np.uint32(n_bits)

    def distances(self, X: np.ndarray) -> np.ndarray:
        """(N, L, b): how far each vector is from each plane, negative on the 0 side."""
        return ((X - self.centre) @ self.planes.T).reshape(len(X), self.n_tables, self.n_bits)

    def keys(self, distances: np.ndarray) -> np.ndarray:
        """(N, L) uint32: every vector's key in each table. Example, 3 bits, table 2: the sides
        1, 1, 0 are the code 1 + 2 = 3, and the key is 2 x 8 + 3 = 19."""
        return (distances >= 0) @ self.bit_values + self.table_values

    def hash(self, X: np.ndarray) -> np.ndarray:
        """`keys` of any number of vectors, a few thousand at a time to save memory."""
        keys = np.empty((len(X), self.n_tables), dtype=np.uint32)

        def hash_chunk(start: int, stop: int) -> None:
            keys[start:stop] = self.keys(self.distances(X[start:stop]))

        run_chunks(hash_chunk, len(X), _HASH_ROWS)
        return keys

    def probe_keys(self, distances: np.ndarray, n_probes: int) -> np.ndarray:
        """(Q, L x n_probes): the keys to look up for each query.

        In every table its own key, then the same with one bit flipped, for the n_probes - 1 bits
        whose planes are closest to the query. A neighbour is most likely to be on the other side
        of those. XOR with 4 flips the bit worth 4 and leaves the others.
        """
        keys = self.keys(distances)[:, :, None]
        if n_probes > 1:
            closest = np.argsort(np.abs(distances), axis=2, kind="stable")[:, :, : n_probes - 1]
            keys = np.concatenate([keys, keys ^ self.bit_values[closest]], axis=2)
        return keys.reshape(len(distances), -1)


class LSHIndex(Index):
    """L hash tables; a search scores exactly the vectors that share a bucket with the query.

    A code is b bits, one per random plane: on which side of it the vector lies. Every table has
    its own b planes. A bucket is all vectors with the same code in one table. A search looks up
    the query's bucket in every table, takes each vector found once, and computes the exact
    distances (the re-rank). More bits make the buckets smaller: faster, but neighbours are
    missed more often. More tables find more of them and cost memory (`hit_probability`).

    n_probes > 1 (multi-probe) looks into further buckets of the same tables, whose codes differ
    in the bit the query is least sure about. It finds more without more tables.

    Unlike IVF's cells and HNSW's graph, the planes know nothing about the data. So there is no
    training, and `add` works on an empty index; but for the same recall a search has to score
    more vectors.

    What the angle means for each metric:
      cosine  exactly what is asked for: a smaller angle is a smaller distance
      l2      the angle depends on where the origin is, the neighbours do not. So `build` takes
              the mean of its vectors as the origin. It then stays, for queries, for vectors
              added later and in saved files: with another origin the same vector would get
              another code. An index that was only ever added to uses 0; if its vectors all lie
              far from 0 on one side, they share a few buckets, and a search is right but slow
      dot     the code ignores the length of a vector, while a long one can win with a larger
              angle. Expect lower recall

    A search may find fewer than k vectors, however many are stored: nothing else was in its
    buckets. The rest is padding, as always. With a filter there are always k results if k
    vectors pass: a query that finds fewer scores every vector that passes.

    The tables: one sorted array of keys (table number, then code) with the row of each entry
    next to it, so a bucket is a slice that a binary search finds. A dict of lists would need 5 to
    24 times the memory, and an array with a place for every possible code 2^b places per table.

    Complexity (N vectors, D dimensions, L tables, b bits, T probes, C vectors found):
        build               O(N L b D) to hash + O(L N log N) to sort
        add of B            O(B L b D) to hash + O(N L) to move the entries: add in batches
        delete of B         O(N L); compact O(N (D + L))
        search              O(L b D) to hash + O(L T log(N L)) to look up + O(C log C + C D)
        memory              the store + 8 B x L per vector + the planes, L x b x D x 4 B
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        n_tables: int = 16,
        n_bits: int = 12,
        n_probes: int = 3,
        *,
        seed: int = 0,
    ) -> None:
        """`n_probes` is the number of buckets per table, at most n_bits + 1 (every bit flipped
        once); it can be changed later. The default is 3 because more buckets cost time but no
        memory: with 16 tables of 12 bits, 3 find 98% of the neighbours and 1 finds 81% (E13).
        A bucket holds about N / 2^n_bits vectors if they are spread evenly, and many more if they
        come in groups."""
        self._store = VectorStore(dim, metric)  # also validates dim and metric
        n_tables = _check_count("n_tables", n_tables, MAX_TABLES)
        n_bits = _check_count("n_bits", n_bits, MAX_BITS)
        self._n_probes = _check_count("n_probes", n_probes)
        self._seed = seed
        self._hasher = _Hasher(dim, n_tables, n_bits, seed)
        self._keys = np.empty(0, dtype=np.uint32)  # ascending, one entry per vector and table
        self._rows = np.empty(0, dtype=np.int32)  # the row of each entry, ascending in a bucket

    # --- read-only information -----------------------------------------------------

    @property
    def dim(self) -> int:
        return self._store.dim

    @property
    def metric(self) -> str:
        return self._store.metric

    def __len__(self) -> int:
        return len(self._store)

    @property
    def n_tables(self) -> int:
        return self._hasher.n_tables

    @property
    def n_bits(self) -> int:
        return self._hasher.n_bits

    @property
    def n_probes(self) -> int:
        """Buckets per table that a search looks into. Change it freely: no rebuild needed."""
        return self._n_probes

    @n_probes.setter
    def n_probes(self, value: int) -> None:
        self._n_probes = _check_count("n_probes", value)

    @property
    def nbytes(self) -> int:
        tables = self._keys.nbytes + self._rows.nbytes
        return self._store.nbytes + tables + self._hasher.planes.nbytes + self._hasher.centre.nbytes

    # --- building ----------------------------------------------------------------------

    def build(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Replace the contents. Invalid data keeps the old index. The planes stay the same."""
        store = VectorStore(self.dim, self.metric)
        store.add_batch(ids, vectors)  # raises before anything of self changes
        self._store = store
        if self.metric == "l2" and len(store):
            self._hasher.centre = store.vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
        self._fill(self._hasher.hash(store.vectors), np.arange(len(store)))

    def _fill(self, keys: np.ndarray, rows: np.ndarray) -> None:
        """The tables from the (N, L) keys of these rows, which are ascending.

        One sort per table, and the sorted tables one after the other: that is the order of the
        keys, because the table number is their highest part. A stable sort leaves the rows of a
        bucket in ascending order.
        """
        order = np.argsort(keys, axis=0, kind="stable")
        self._keys = np.take_along_axis(keys, order, axis=0).ravel(order="F")
        self._rows = rows[order].ravel(order="F").astype(np.int32)

    def add(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Merge the new entries into the sorted ones. The planes and the origin stay the same."""
        rows = self._store.add_batch(ids, vectors)  # validates; all-or-nothing
        keys = self._hasher.hash(self._store.vectors[rows])
        order = np.argsort(keys.ravel(), kind="stable")
        keys, rows = keys.ravel()[order], np.repeat(rows, self.n_tables)[order]
        # New rows are higher than all old ones, so in a bucket they come after them ("right").
        places = np.searchsorted(self._keys, keys, side="right")
        self._keys = np.insert(self._keys, places, keys)
        self._rows = np.insert(self._rows, places, rows)

    # --- deleting (see Index.delete and Index.compact) ------------------------------------

    @property
    def dead_fraction(self) -> float:
        return self._store.dead_fraction

    def delete(self, ids: ArrayLike, *, auto_compact: bool = True) -> None:
        """Takes the entries out of the tables, so no search sees the dead rows."""
        if len(self._store.delete(ids)):
            left = (self._store.row_to_id >= 0)[self._rows]
            self._keys, self._rows = self._keys[left], self._rows[left]
        if auto_compact:
            self._compact_if_needed()

    def compact(self) -> None:
        if len(self._store.dead_rows):
            new_row = np.empty(self._store.n_rows, dtype=np.int32)
            kept = self._store.compact()
            new_row[kept] = np.arange(len(kept))
            self._rows = new_row[self._rows]  # the order does not change

    # --- saving and loading (see Index.save and Index.load) ------------------------------

    def save(self, path: str | Path, *, metadata: np.ndarray | None = None) -> None:
        """Saves every row's keys (0 for a dead row), not the sorted tables: half the size, and
        load makes the tables again. The planes are saved, because another version of NumPy may
        draw others from the same seed."""
        keys = np.zeros((self._store.n_rows, self.n_tables), dtype=np.uint32)
        keys[self._rows, self._keys >> np.uint32(self.n_bits)] = self._keys
        params = {
            "n_tables": self.n_tables,
            "n_bits": self.n_bits,
            "n_probes": self._n_probes,
            "seed": self._seed,
        }
        header = {"type": "lsh", **self._store.saved_header(), "params": params}
        hashing = {"planes": self._hasher.planes, "centre": self._hasher.centre, "keys": keys}
        save_folder(path, header, self._store.saved_arrays() | hashing, metadata)

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """O(L N log N) with mmap, to sort the tables, plus O(ND) without."""
        header, arrays = load_folder(path, "lsh", mmap=mmap)
        with rebuilding(path):
            index = cls(header["dim"], header["metric"], **header["params"])
            index._store = VectorStore.from_saved(header, arrays)
            hasher, n = index._hasher, index._store.n_rows
            hasher.planes = check_array(arrays, "planes", np.float32, hasher.planes.shape)
            hasher.centre = check_array(arrays, "centre", np.float32, (index.dim,))
            keys = check_array(arrays, "keys", np.uint32, (n, index.n_tables))
            live = np.flatnonzero(index._store.row_to_id >= 0)
            keys = np.asarray(keys)[live]
            if (keys >> np.uint32(index.n_bits) != np.arange(index.n_tables)).any():
                raise ValueError("keys.npy holds a key of another table")
            index._fill(keys, live)
        return index

    # --- searching ---------------------------------------------------------------------

    def search(
        self,
        query: ArrayLike,
        k: int,
        *,
        n_probes: int | None = None,
        allowed: RowFilter | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query among the vectors in its buckets."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError(f"query must have shape (D,), got {query.shape}; use search_batch")
        ids, dists = self.search_batch(query[None, :], k, n_probes=n_probes, allowed=allowed)
        return ids[0], dists[0]

    def search_batch(
        self,
        queries: ArrayLike,
        k: int,
        *,
        n_probes: int | None = None,
        allowed: RowFilter | None = None,
        n_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ids (Q, k) and distances (Q, k), best first, padded with -1 / +inf.

        Hashing and looking up are done for a whole chunk of queries at once. Scoring is one query
        at a time, because each query has found other vectors.
        """
        queries, n_probes = self._check_queries(queries, n_probes)
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        self._check_filter(allowed)
        ids = np.full((len(queries), k), MISSING_ID, dtype=np.int64)
        dists = np.full((len(queries), k), np.inf, dtype=np.float32)
        store = self._store
        X, sq_norms, row_to_id = store.vectors, store.sq_norms, store.row_to_id

        def search_chunk(start: int, stop: int) -> None:
            score_all = []  # queries that score every vector that passes the filter
            for i, rows in enumerate(self._found(queries[start:stop], n_probes), start):
                if allowed is not None:
                    found, rows = len(rows), rows[allowed.mask[rows]]
                    # Too few results, or it costs no more than this search does without a filter.
                    if len(rows) < k or len(allowed.rows) <= found:
                        score_all.append(i)
                        continue
                d = store_distances(queries[i : i + 1], X[rows], sq_norms[rows], self.metric)[0]
                best, best_d = topk(d, k)
                ids[i, : len(best)] = row_to_id[rows[best]]
                dists[i, : len(best)] = best_d
            if score_all:
                ids[score_all], dists[score_all] = scan(store, queries[score_all], k, allowed)

        run_chunks(search_chunk, len(queries), CHUNK_QUERIES, n_threads)
        return ids, dists

    def candidates(self, queries: ArrayLike, n_probes: int | None = None) -> list[np.ndarray]:
        """For each query, the ids of the vectors in its buckets: those `search_batch` scores."""
        queries, n_probes = self._check_queries(queries, n_probes)
        return [self._store.row_to_id[rows] for rows in self._found(queries, n_probes)]

    def _check_queries(self, queries: ArrayLike, n_probes: int | None) -> tuple[np.ndarray, int]:
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (Q, {self.dim}), got {queries.shape}")
        n_probes = self._n_probes if n_probes is None else _check_count("n_probes", n_probes)
        return queries, n_probes

    def _found(self, queries: np.ndarray, n_probes: int) -> list[np.ndarray]:
        """For each query, the rows in its buckets, each once and in ascending order, so that ties
        go to the lower row as in FlatIndex.

        A bucket is keys[first:last]. All positions of a query's buckets come from one formula
        instead of a loop. Example: the slices 5:7 and 20:23 have sizes 2 and 3 and start at
        places 0 and 2 of the result, so [0 1 2 3 4] + [5 5 18 18 18] = [5 6 20 21 22].
        """
        keys = self._hasher.probe_keys(self._hasher.distances(queries), n_probes)
        first = np.searchsorted(self._keys, keys, side="left")
        sizes = np.searchsorted(self._keys, keys, side="right") - first
        ends = np.cumsum(sizes, axis=1)
        shifts = first - (ends - sizes)
        return [
            _distinct(self._rows[np.arange(ends[i, -1]) + np.repeat(shifts[i], sizes[i])])
            for i in range(len(queries))
        ]


def _distinct(rows: np.ndarray) -> np.ndarray:
    """The different numbers in `rows`, ascending. Sorts `rows` itself, so pass a copy.

    np.unique gives the same, but took 656 us instead of 60 us for 9,500 numbers (NumPy 2.5 fills
    a hash table first): almost half of the time of a search.
    """
    rows.sort()
    new = np.ones(len(rows), dtype=bool)
    np.not_equal(rows[1:], rows[:-1], out=new[1:])
    return rows[new]
