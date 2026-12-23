"""The engine: one front door (a facade) for creating a collection, inserting and searching.

The CLI, the REST API and the RAG app talk only to `VectorForge`, never to an index directly,
so switching from brute force to an approximate index is one string: `index="hnsw"`.
"""

from typing import NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.indexes.flat import FlatIndex

# Index types by name. Each later index (IVF, HNSW, LSH, PQ) adds one line here.
INDEXES: dict[str, type[Index]] = {"flat": FlatIndex}


class Hit(NamedTuple):
    """One search result. `distance` follows the score convention: smaller = more similar."""

    id: int
    distance: float


class VectorForge:
    """A collection of vectors behind one index.

    It adds two things to the index it wraps:
      - friendly input shapes: `insert` takes one vector or a batch
      - results for people: a list of Hit(id, distance), best first, without the (-1, +inf)
        padding an index adds to stay rectangular when fewer than k neighbours exist

    Complexity: whatever the index costs, plus O(k) per search to build the hits.
    """

    def __init__(self, index: Index) -> None:
        self._index = index

    @classmethod
    def create(cls, dim: int, metric: str = "l2", index: str = "flat") -> Self:
        """A new, empty collection. `index` names the index type (a key of INDEXES)."""
        if index not in INDEXES:
            choices = ", ".join(sorted(INDEXES))
            raise ValueError(f"unknown index {index!r}; choose one of: {choices}")
        return cls(INDEXES[index](dim, metric))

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

    def insert(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Add vectors with their ids: one id + one vector (D,), or ids (B,) + vectors (B, D).

        All checks (dimension, duplicate or negative ids, NaN) happen in the store before
        anything is written, so a bad batch changes nothing.
        """
        ids, vectors = np.asarray(ids), np.asarray(vectors)
        if ids.ndim == 0 and vectors.ndim == 1:  # a single vector: make it a batch of one
            ids, vectors = ids[None], vectors[None, :]
        self._index.add(ids, vectors)

    def search(self, query: ArrayLike, k: int = 10) -> list[Hit]:
        """The k stored vectors nearest to `query` (D,), best first.

        Returns fewer than k hits when the collection holds fewer than k vectors.
        """
        ids, dists = self._index.search(query, k)
        keep = ids != MISSING_ID
        # .tolist() turns NumPy scalars into plain Python int/float (printable, JSON-ready)
        return [Hit(i, d) for i, d in zip(ids[keep].tolist(), dists[keep].tolist(), strict=True)]
