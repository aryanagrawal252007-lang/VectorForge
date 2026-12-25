"""The interface every index implements, so benchmarks and the engine can swap indexes freely."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

MISSING_ID = -1  # pads results when fewer than k neighbours exist (reserved by VectorStore)


def pad_results(ids: np.ndarray, dists: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad (Q, k') results to exactly (Q, k) with id -1 and distance +inf.

    Keeps batch results rectangular even when an index finds fewer than k neighbours (k > N
    here; later, an approximate index that finds too few candidates). +inf sorts after every
    real distance, so a padded slot can never be mistaken for a neighbour.
    """
    missing = k - ids.shape[1]
    if missing <= 0:
        return ids, dists
    q = ids.shape[0]
    ids = np.concatenate([ids, np.full((q, missing), MISSING_ID, dtype=np.int64)], axis=1)
    dists = np.concatenate([dists, np.full((q, missing), np.inf, dtype=dists.dtype)], axis=1)
    return ids, dists


class Index(ABC):
    """What every VectorForge index can do.

    Benchmarks, tests and the engine only talk to this interface, so replacing FlatIndex by
    an approximate index is a one-line change. Python refuses to create an instance of a
    subclass that has not implemented every abstract method.

    Rules shared by all indexes:
      - distances follow the score convention: smaller = more similar (DESIGN.md, step 6)
      - a search returns exactly k results per query, best first; missing slots are padded
        with id -1 and distance +inf (`pad_results`)
      - ids are the user's non-negative integer ids (see VectorStore)
    """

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
    def delete(self, ids: ArrayLike) -> None:
        """Remove vectors by id (step 21)."""

    @abstractmethod
    def search(self, query: ArrayLike, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query (D,): ids (k,) int64 and distances (k,)."""

    @abstractmethod
    def search_batch(self, queries: ArrayLike, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of each query (Q, D): ids (Q, k) and distances (Q, k)."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Write the index to a folder of .npy files + header.json (step 20; no pickle)."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> Self:
        """Read an index written by `save` (step 20)."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of vectors stored."""
