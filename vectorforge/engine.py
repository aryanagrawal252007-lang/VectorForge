"""The engine: one front door (a facade) for creating a collection, inserting and searching.

The CLI, the REST API and the RAG app talk only to `VectorForge`, never to an index directly,
so switching from brute force to an approximate index is one string: `index="hnsw"`.
"""

from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.persistence import IndexFileError, read_header

# Index types by name, the same names as in a saved index's header. Each later index (LSH, PQ)
# adds one line here.
INDEXES: dict[str, type[Index]] = {"flat": FlatIndex, "ivf": IVFIndex, "hnsw": HNSWIndex}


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

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False) -> Self:
        """The collection saved at `path`, whatever its index type: the header says which.

        Index.load explains `mmap`, and what adding to a loaded index costs.
        """
        name = read_header(path).get("type")
        if not isinstance(name, str) or name not in INDEXES:
            raise IndexFileError(f"{path} holds an index of unknown type {name!r}")
        return cls(INDEXES[name].load(path, mmap=mmap))

    def save(self, path: str | Path) -> None:
        """Write the collection to the folder `path`, replacing the one saved there before."""
        self._index.save(path)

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

    def delete(self, ids: ArrayLike) -> None:
        """Delete one id or many. Index.delete explains what happens to the vectors.

        An unknown id raises ValueError and nothing is deleted. To change a vector, delete its
        id and insert it again.
        """
        self._index.delete(np.atleast_1d(np.asarray(ids)))

    def compact(self) -> None:
        """Remove deleted vectors from memory for good (delete does this by itself at times)."""
        self._index.compact()

    def search(self, query: ArrayLike, k: int = 10) -> list[Hit]:
        """The k stored vectors nearest to `query` (D,), best first.

        Returns fewer than k hits when the collection holds fewer than k vectors.
        """
        ids, dists = self._index.search(query, k)
        keep = ids != MISSING_ID
        # .tolist() turns NumPy scalars into plain Python int/float (printable, JSON-ready)
        return [Hit(i, d) for i, d in zip(ids[keep].tolist(), dists[keep].tolist(), strict=True)]
