"""The interface every index implements, so benchmarks and the engine can swap indexes freely."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.store import RowFilter, VectorStore

MISSING_ID = -1  # pads results when fewer than k neighbours exist (reserved by VectorStore)
# Queries per chunk in every search_batch. Fewer cost brute force speed (its matrix multiply needs
# some rows to be fast), more leave the processor's cache: 100K vectors, one thread, 8 / 32 / 128
# queries: 1.10 / 0.78 / 1.35 ms per query.
CHUNK_QUERIES = 32
COMPACT_ABOVE = 0.2  # share of dead rows above which `delete` compacts by itself


class Index(ABC):
    """What every VectorForge index can do.

    Benchmarks, tests and the engine only talk to this interface, so replacing FlatIndex by
    an approximate index is a one-line change. Python refuses to create an instance of a
    subclass that has not implemented every abstract method.

    Rules shared by all indexes:
      - distances follow the score convention: smaller = more similar (DESIGN.md, step 6)
      - a search returns exactly k results per query, best first; missing slots are padded
        with id -1 and distance +inf, which sorts after every real distance
      - ids are the user's non-negative integer ids (see VectorStore)
      - the vectors are rows of a VectorStore, and rows never leave the index
      - any number of threads may search one index at the same time, but not during a build, add,
        delete or compact, and not before load has returned it. No index checks this: whoever
        changes an index that others are searching has to put a lock around both
    """

    _store: VectorStore

    @property
    @abstractmethod
    def dim(self) -> int:
        """Length D of every vector in this index."""

    @property
    @abstractmethod
    def metric(self) -> str:
        """The distance used: "l2", "cosine" or "dot" (see vectorforge.metrics)."""

    @property
    @abstractmethod
    def nbytes(self) -> int:
        """Memory the index holds, in bytes (vectors, ids, and its own structures: lists,
        graph, codes). Benchmarks report it to compare indexes, e.g. PQ vs Flat."""

    @abstractmethod
    def build(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Replace the contents with these vectors (bulk load; approximate indexes train here)."""

    @abstractmethod
    def add(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Insert more vectors without rebuilding."""

    @abstractmethod
    def delete(self, ids: ArrayLike, *, auto_compact: bool = True) -> None:
        """Remove vectors by id: from now on no search returns them, and their ids are free.

        All-or-nothing: an unknown id raises ValueError and nothing is deleted. The rows stay as
        tombstones, so the numbers of a deleted vector remain in memory and in saved files until
        `compact`. That runs by itself once more than 20% of the rows are dead (COMPACT_ABOVE),
        unless auto_compact is False. Copying the other 80% then costs at most 4 row copies per
        deleted row, so compacting is O(D) amortised per delete.
        """

    @abstractmethod
    def compact(self) -> None:
        """Remove the rows of deleted vectors for good and free their memory. Searches give the
        same results before and after. Does nothing if no vector was deleted."""

    @property
    @abstractmethod
    def dead_fraction(self) -> float:
        """Share of the rows that belong to deleted vectors."""

    def _compact_if_needed(self) -> None:
        if self.dead_fraction > COMPACT_ABOVE:
            self.compact()

    def allow(self, ids: ArrayLike) -> RowFilter:
        """A filter for searches of this index that may only return these ids: `allowed=...`.

        Make it once and use it for many searches: it costs O(N), which for a graph search is
        more than the search itself. Ids that are not stored are ignored. Any change to the index
        makes it invalid, and using it then raises ValueError.
        """
        return self._store.allow(ids)

    def accepts(self, allowed: RowFilter) -> bool:
        """Whether this filter was made by this index in its present state."""
        return allowed.state is self._store.state

    def _check_filter(self, allowed: RowFilter | None) -> None:
        if allowed is not None and not (isinstance(allowed, RowFilter) and self.accepts(allowed)):
            raise ValueError(
                "`allowed` must be a filter from this index's allow(ids), made after the last "
                "change to the index"
            )

    @abstractmethod
    def search(
        self, query: ArrayLike, k: int, *, allowed: RowFilter | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query (D,): ids (k,) int64 and distances (k,)."""

    @abstractmethod
    def search_batch(
        self,
        queries: ArrayLike,
        k: int,
        *,
        allowed: RowFilter | None = None,
        n_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of each query (Q, D): ids (Q, k) and distances (Q, k).

        With `allowed`, among the vectors that pass: every result passes, and there are k of
        them whenever at least k vectors pass. The distances are the same as without a filter.

        `n_threads` threads share the batch, CHUNK_QUERIES queries at a time (see
        vectorforge.threads). The results are the same, bit for bit, for every number of threads.
        It answers more queries per second; no single query gets faster, so a batch that fits
        into one chunk gains nothing.
        """

    @abstractmethod
    def save(self, path: str | Path, *, metadata: np.ndarray | None = None) -> None:
        """Write the index to the folder `path`: header.json and one .npy file per array.

        `metadata` is for the engine: bytes to keep in the same folder. An index does not read
        them, so loading an index without the engine and saving it again leaves them out.

        An index saved there before is replaced only once the new one is complete. A folder
        that holds anything else is refused (vectorforge.persistence).
        """

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """The index that `save` wrote to `path`: it gives the same results as the saved one.

        Raises IndexFileError, with the reason, if the folder is missing, damaged, of another
        format version or of another index type.

        mmap=False reads every file into memory. mmap=True maps them: the arrays look the same,
        but the system reads a page (4 KB) from the disk when something first touches it. So
        loading hardly depends on the size of the vectors, and the first searches pay for the
        reading instead. Use it for an index larger than memory, or to share one copy in memory
        between programs. `nbytes` counts mapped arrays in full, whether read yet or not.

        Adding to a loaded index, mapped or not: a saved index has no spare room, so the first
        `add` copies all the vectors into new arrays in memory, twice as big. After it, a mapped
        index needs as much memory as any other. The files never change until the next `save`.
        """

    @abstractmethod
    def __len__(self) -> int:
        """Number of vectors stored, without the deleted ones."""
