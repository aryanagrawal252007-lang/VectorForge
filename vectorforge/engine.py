"""The engine: one front door (a facade) for creating a collection, inserting and searching.

The CLI, the REST API and the RAG app talk only to `VectorForge`, never to an index directly,
so switching from brute force to an approximate index is one string: `build("hnsw")`.
"""

import inspect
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

# Settings that only change how a search works, so they need no rebuild. No index has all of them.
SEARCH_SETTINGS = ("nprobe", "ef_search", "n_probes", "rerank")


def index_settings(index: str) -> list[str]:
    """The names of the settings that this index type takes, besides dim and metric.

    Read from the signature of its __init__, so a new setting needs no second list here.
    `compiled` is left out: it says how this computer runs HNSW and nothing about the index.
    """
    if index not in INDEXES:
        choices = ", ".join(sorted(INDEXES))
        raise ValueError(f"unknown index {index!r}; choose one of: {choices}")
    names = inspect.signature(INDEXES[index]).parameters
    return [name for name in names if name not in ("dim", "metric", "compiled")]


def _check_values(settings: Mapping[str, Any]) -> None:
    """Two checks that the indexes leave to NumPy and Numba, whose errors nobody understands. All
    others are made by the index itself."""
    for name, value in settings.items():
        if isinstance(value, int) and abs(value) >= 2**63:
            raise ValueError(f"{name} = {value} is too large")
    seed = settings.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise ValueError(f"seed must be a whole number from 0 on, got {seed!r}")


def check_settings(index: str, settings: Mapping[str, Any]) -> None:
    """Raise ValueError for an unknown index type, or a setting it does not have.

    For settings that come from outside, call this before `create` or `build`. Python would take
    one that is named like an argument of theirs ("dim", "n_threads") for that argument.
    """
    known = index_settings(index)
    unknown = [name for name in settings if name not in known]
    if unknown:
        raise ValueError(f"{index} has no setting {unknown[0]!r}; it has: {', '.join(known)}")
    _check_values(settings)


def _make_index(index: str, dim: int, metric: str, settings: Mapping[str, Any]) -> Index:
    """A new, empty index. Without the check a wrong name would be a TypeError about __init__."""
    check_settings(index, settings)
    return INDEXES[index](dim, metric, **settings)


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
    of them saves or runs `rebuilt`. None of that may run during an insert, delete, build or
    compact, and nothing may use a collection before load has returned it: such a search could see
    half of the change. Nothing here checks this; whoever changes a collection that others are
    searching has to put a lock around both, as the REST API does (vectorforge.api).
    """

    def __init__(self, index: Index) -> None:
        self._index = index
        self._metadata = MetadataStore()
        self._filters: dict[tuple, RowFilter] = {}  # the last ones used, newest last
        self._filters_lock = threading.Lock()  # held while that dict is looked at or changed

    @classmethod
    def create(cls, dim: int, metric: str = "l2", index: str = "flat", **settings: Any) -> Self:
        """A new, empty collection. `index` names the index type (a key of INDEXES), `settings` are
        the ones of that type: create(128, index="hnsw", m=32).

        The default is brute force, which can be filled and searched at once. IVF, IVF-PQ, PQ and
        int8 have to learn from typical vectors before the first insert. So insert into a
        brute-force collection, then call `build`.
        """
        return cls(_make_index(index, dim, metric, settings))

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

    @property
    def next_id(self) -> int:
        """One more than the largest id in use, 0 for an empty collection: ids for vectors that
        come without any. If the largest one was deleted, its number is given out again."""
        ids = self._index._store.row_to_id
        return int(ids.max()) + 1 if len(ids) else 0  # a deleted row has -1

    def info(self) -> dict[str, Any]:
        """What a person wants to know about the collection. O(rows with metadata)."""
        store = self._index._store
        names = {type_: name for name, type_ in INDEXES.items()}
        name = names.get(type(self._index), type(self._index).__name__)
        settings = {
            setting: getattr(self._index, setting)
            for setting in (index_settings(name) if name in INDEXES else [])
            if setting != "storage" and hasattr(self._index, setting)
        }
        return {
            "index": name,
            "settings": settings,
            "storage": store.storage,
            "dim": self.dim,
            "metric": self.metric,
            "vectors": len(self),
            "deleted": len(store.dead_rows),
            "with_metadata": len(self._metadata),
            "nbytes": self._index.nbytes,
        }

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

    def build(self, index: str, *, n_threads: int = 1, **settings: Any) -> None:
        """Put the same vectors behind another index, or behind the same type with other settings.

        Ids and metadata stay. Deleted vectors are left out. The new index is finished before it
        replaces the old one, so an error changes nothing; until then both are in memory.
        `rebuilt` explains the rest.
        """
        self._index = self.rebuilt(index, n_threads=n_threads, **settings)._index
        self._filters.clear()  # they were made by the old index

    def rebuilt(self, index: str, *, n_threads: int = 1, **settings: Any) -> Self:
        """A new collection with the same vectors behind another index. This one stays as it is.

        For a server: it only reads, so searches may go on meanwhile, on this collection. The
        caller then uses the new one instead. Both share one metadata store, so do not change
        either of them before the old one is no longer used.

        It needs the exact vectors. A collection whose storage is int8, pq or none has kept only
        rounded ones, or none. Building from rounded vectors would round them a second time and
        nobody would notice the loss, so that is an error.

        Costs what the index's own `build` costs. n_threads > 1 works for IVF and IVF-PQ.
        """
        store = self._index._store
        if store.storage != "float32":
            raise ValueError(
                f"this collection has storage {store.storage!r}, so the exact vectors are gone: "
                "insert them into a new collection and build that one"
            )
        if len(store) == 0:
            raise ValueError("the collection is empty: insert vectors before building an index")
        new = _make_index(index, self.dim, self.metric, settings)
        options = {}
        if "n_threads" in inspect.signature(new.build).parameters:
            options["n_threads"] = n_threads
        elif n_threads != 1:
            raise ValueError(f"{index} is always built by one thread, got n_threads = {n_threads}")
        ids, vectors = store.row_to_id, store.vectors
        if len(store.dead_rows):  # copies the rest; without deletes nothing is copied here
            alive = ids >= 0
            ids, vectors = ids[alive], vectors[alive]
        new.build(ids, vectors, **options)
        collection = type(self)(new)
        collection._metadata = self._metadata
        return collection

    def set_search(self, **settings: int) -> None:
        """Change settings that need no rebuild: nprobe, ef_search, n_probes or rerank, whichever
        this index has. All names are checked before anything changes."""
        known = [name for name in SEARCH_SETTINGS if hasattr(self._index, name)]
        for name in settings:
            if name not in known:
                has = f"it has: {', '.join(known)}" if known else "it has none"
                index = self.info()["index"]
                raise ValueError(f"{name!r} is no search setting of this {index} index; {has}")
        _check_values(settings)
        for name, value in settings.items():
            setattr(self._index, name, value)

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
        if not np.isfinite(np.asarray(query, dtype=np.float32)).all():
            raise ValueError("the query contains NaN or infinity")  # its distances would all be NaN
        most = max(1, len(self))
        if isinstance(k, int | np.integer) and k > most:
            k = most  # an index pads its answer to k, and a huge k would fill the memory
        ids, dists = self._index.search(query, k, allowed=self._filter(where))
        keep = ids != MISSING_ID
        # .tolist() turns NumPy scalars into plain Python int/float (printable, JSON-ready)
        return [Hit(i, d) for i, d in zip(ids[keep].tolist(), dists[keep].tolist(), strict=True)]
