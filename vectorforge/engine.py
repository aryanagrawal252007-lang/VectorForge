"""The engine: one front door (a facade) for creating a collection, inserting and searching.

The CLI, the REST API and the RAG app talk only to `VectorForge`, never to an index directly,
so switching from brute force to an approximate index is one string: `index="hnsw"`.
"""

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.ivf_pq import IVFPQIndex
from vectorforge.indexes.lsh import LSHIndex
from vectorforge.indexes.pq import PQIndex
from vectorforge.metadata import MetadataStore, compile_filter
from vectorforge.persistence import (
    IndexFileError,
    load_metadata,
    read_header,
    rebuilding,
)
from vectorforge.store import RowFilter

# Index types by name, the same names as in a saved index's header. A later index adds one line.
INDEXES: dict[str, type[Index]] = {
    "flat": FlatIndex,
    "ivf": IVFIndex,
    "hnsw": HNSWIndex,
    "lsh": LSHIndex,
    "pq": PQIndex,
    "ivfpq": IVFPQIndex,
}
_KEPT_FILTERS = 8  # each holds N bytes + 8 per vector that passes (IVF: 16)


class Hit(NamedTuple):
    """One search result. `distance` follows the score convention: smaller = more similar."""

    id: int
    distance: float


class VectorForge:
    """A collection of vectors behind one index, with optional metadata for each vector.

    It adds to the index it wraps:
      - metadata and filters: `insert(..., metadata=...)`, `search(..., where=...)`. The rules for
        comparing are in vectorforge.metadata
      - friendly input shapes: `insert` takes one vector or a batch
      - results for people: a list of Hit(id, distance), best first, without the (-1, +inf)
        padding an index adds to stay rectangular when fewer than k neighbours exist

    Complexity: whatever the index costs, plus O(k) per search to build the hits. A filter that
    was not used since the last change costs O(N) once (Index.allow, MetadataStore.ids_where).

    Threads: any number of threads may search and read metadata at the same time, also while one
    of them saves. None of that may run during an insert, a delete or a compact, and nothing may
    use a collection before load has returned it: such a search could see half of the change.
    Nothing here checks this; whoever changes a collection that others are searching has to put a
    lock around both.
    """

    def __init__(self, index: Index) -> None:
        self._index = index
        self._metadata = MetadataStore()
        self._filters: dict[tuple, RowFilter] = {}  # the last ones used, newest last
        self._filters_lock = threading.Lock()  # held while that dict is looked at or changed

    @classmethod
    def create(cls, dim: int, metric: str = "l2", index: str = "flat") -> Self:
        """A new, empty collection. `index` names the index type (a key of INDEXES)."""
        if index not in INDEXES:
            choices = ", ".join(sorted(INDEXES))
            raise ValueError(f"unknown index {index!r}; choose one of: {choices}")
        return cls(INDEXES[index](dim, metric))

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """The collection saved at `path`, whatever its index type: the header says which.

        Index.load explains `mmap`, and what adding to a loaded index costs.
        """
        name = read_header(path).get("type")
        if not isinstance(name, str) or name not in INDEXES:
            raise IndexFileError(f"{path} holds an index of unknown type {name!r}")
        engine = cls(INDEXES[name].load(path, mmap=mmap))
        data = load_metadata(path)
        if data is not None:
            with rebuilding(path):
                engine._metadata = MetadataStore.from_bytes(data)
                ids = engine._metadata.ids()
                if len(engine._index.allow(ids).rows) != len(ids):
                    raise ValueError("there is metadata for ids that are not in the index")
        return engine

    def save(self, path: str | Path) -> None:
        """Write the collection to the folder `path`, replacing the one saved there before.

        Vectors and metadata are replaced together: after a crash both are the old ones or both
        the new ones (vectorforge.persistence).
        """
        self._index.save(path, metadata=self._metadata.to_bytes() if len(self._metadata) else None)

    @property
    def index(self) -> Index:
        """The index doing the work (benchmarks and tests use it directly)."""
        return self._index

    @property
    def dim(self) -> int:
        return self._index.dim

    @property
    def metric(self) -> str:
        return self._index.metric

    def __len__(self) -> int:
        return len(self._index)

    def __repr__(self) -> str:
        name = type(self._index).__name__
        return f"VectorForge({name}, dim={self.dim}, metric={self.metric!r}, size={len(self)})"

    def insert(
        self,
        ids: ArrayLike,
        vectors: ArrayLike,
        metadata: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Add vectors with their ids: one id + one vector (D,), or ids (B,) + vectors (B, D).

        `metadata` is one dict for one vector, or a list with one dict per vector.

        All-or-nothing for vectors and metadata together. The metadata goes first, into a
        transaction. The index then makes all its checks (dimension, duplicate or negative ids,
        NaN) before it writes anything. If either refuses, the transaction is undone.
        """
        ids, vectors = np.asarray(ids), np.asarray(vectors)
        if ids.ndim == 0 and vectors.ndim == 1:  # a single vector: make it a batch of one
            ids, vectors = ids[None], vectors[None, :]
            metadata = None if metadata is None else [metadata]
        with self._metadata.transaction():
            if metadata is not None:
                self._metadata.add(ids, metadata)
            self._index.add(ids, vectors)

    def delete(self, ids: ArrayLike) -> None:
        """Delete one id or many. Index.delete explains what happens to the vectors; their
        metadata is erased at once.

        An unknown id raises ValueError and nothing is deleted. To change a vector or its
        metadata, delete its id and insert it again.
        """
        ids = np.atleast_1d(np.asarray(ids))
        with self._metadata.transaction():
            self._metadata.delete(ids)
            self._index.delete(ids)

    def compact(self) -> None:
        """Remove deleted vectors from memory for good (delete does this by itself at times)."""
        self._index.compact()

    def metadata(self, vector_id: int) -> dict[str, str | int | float | bool]:
        """The metadata of one vector; {} if it has none."""
        return self._metadata.get(vector_id)

    def _filter(self, where: Mapping[str, Any] | None) -> RowFilter | None:
        """The filter for `where`: the one made last time, if nothing has changed since.

        A new filter is made without holding the lock, so searches whose filter is ready do not
        wait for it. Two threads that need the same new filter at the same time both make it:
        wasted time, but the same filter.
        """
        if where is None or where == {}:  # no conditions: everything passes
            return None
        key = compile_filter(where)
        with self._filters_lock:
            allowed = self._filters.get(key)
        if allowed is None or not self._index.accepts(allowed):
            allowed = self._index.allow(self._metadata.ids_where(where))
        with self._filters_lock:
            self._filters.pop(key, None)
            self._filters[key] = allowed  # at the end: the one used last
            if len(self._filters) > _KEPT_FILTERS:
                del self._filters[next(iter(self._filters))]  # the one not used for longest
        return allowed

    def search(
        self, query: ArrayLike, k: int = 10, *, where: Mapping[str, Any] | None = None
    ) -> list[Hit]:
        """The k stored vectors nearest to `query` (D,), best first.

        `where` limits the search to vectors whose metadata fits, for example
        {"category": "cs.CL", "year": {"gte": 2020}} (all conditions must fit; see
        vectorforge.metadata). Making a filter can take longer than the search, so the last few
        are kept and used again until the collection changes.

        Returns fewer than k hits only if fewer than k vectors are stored, or fit.
        """
        ids, dists = self._index.search(query, k, allowed=self._filter(where))
        keep = ids != MISSING_ID
        # .tolist() turns NumPy scalars into plain Python int/float (printable, JSON-ready)
        return [Hit(i, d) for i, d in zip(ids[keep].tolist(), dists[keep].tolist(), strict=True)]
