"""Metadata: what is known about a vector besides its numbers, such as {"category": "cs.CL",
"year": 2023}. Filters ask it one question: which ids fit these conditions?

    where = {"category": "cs.CL", "year": {"gte": 2020, "lt": 2024}}

Every key must fit (AND). A condition is a value to be equal to, or a dict with "in" (a list of
values, any of which may fit) or "gt", "gte", "lt", "lte".

Rules for comparing, which SQLite alone would not give (see `_typed`):
  - A number never equals a text: 2023 is not "2023". 2023 and 2023.0 are the same number.
  - True and False are no numbers: True is not 1. They have no order, so only equality works.
  - Texts are compared exactly (upper and lower case differ) and ordered by their characters'
    code points. Dates written as "2024-01-31" are therefore in the right order.
  - A vector without a key fits no condition on that key. None is refused as a value: leaving the
    key out is the one way to say "unknown".
"""

import math
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.store import _check_ids

# One row per (vector, key). The primary key keeps the table sorted by key, type and value, so the
# ids for one condition lie next to each other: finding them is a binary search, and reading them
# takes time only for the ids that fit. `value` has no declared type, so that SQLite converts
# nothing. The second index finds a vector's metadata, and allows each key once per vector.
_SCHEMA = (
    """CREATE TABLE items (
        key TEXT NOT NULL, type TEXT NOT NULL, value NOT NULL, id INTEGER NOT NULL,
        PRIMARY KEY (key, type, value, id)
    ) WITHOUT ROWID""",
    "CREATE UNIQUE INDEX by_id ON items (id, key)",
)
_COMPARISONS = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
_MAX_IN = 10_000  # SQLite allows 32,766 parameters per query, and a value takes two


def _typed(value: object) -> tuple[str, str | int | float]:
    """(type, what to store) for one value, or ValueError.

    SQLite has no True (it stores 1), and it sorts every text after every number, so that
    year >= 2020 would also find "abc". With the type stored next to each value and part of every
    comparison, neither can happen.
    """
    if isinstance(value, np.generic):
        value = value.item()  # np.int64(3) -> 3
    if isinstance(value, bool):  # before int: in Python True is an int
        return "bool", int(value)
    if isinstance(value, str):
        return "text", value
    if isinstance(value, int) and -(2**63) <= value < 2**63:  # what SQLite can store
        return "number", value
    if isinstance(value, float) and math.isfinite(value):  # SQLite would turn NaN into NULL
        return "number", value
    raise ValueError(
        f"a value must be text, True/False or a finite number of at most 64 bits, got {value!r}"
    )


def _check_key(key: object) -> None:
    if not isinstance(key, str) or not key:
        raise ValueError(f"a metadata key must be a non-empty text, got {key!r}")


def compile_filter(where: Mapping[str, Any]) -> tuple[str, tuple]:
    """(SQL, parameters) for a filter. Two filters that mean the same number, text or bool give
    equal results, so the pair can be used as a dict key.

    The SQL is put together from the fixed pieces below only. Everything the user wrote, keys and
    values alike, is a parameter (?), which SQLite never reads as SQL. So the value
    "'; DROP TABLE items; --" is a text like any other.
    """
    if not isinstance(where, Mapping) or not where:
        raise ValueError(f"a filter is a dict with at least one condition, got {where!r}")
    selects, params = [], []
    for key, condition in where.items():
        _check_key(key)
        if not isinstance(condition, Mapping):
            condition = {"in": [condition]}
        if not condition:
            raise ValueError(f"the condition on {key!r} is empty")
        sql = "SELECT id FROM items WHERE key = ?"
        params.append(key)
        types = set()
        for name, wanted in condition.items():
            if name == "in":
                if isinstance(wanted, str) or not isinstance(wanted, Sequence | np.ndarray | set):
                    raise ValueError(f'"in" needs a list of values for {key!r}, got {wanted!r}')
                if len(wanted) > _MAX_IN:
                    raise ValueError(f'"in" takes at most {_MAX_IN:,} values, got {len(wanted):,}')
                pairs = [_typed(value) for value in wanted]
                if len(pairs) == 1:
                    sql += " AND type = ? AND value = ?"
                elif pairs:
                    sql += f" AND (type, value) IN (VALUES {', '.join(['(?, ?)'] * len(pairs))})"
                else:
                    sql += " AND 0"  # none of no values: nothing fits
                params += [part for pair in pairs for part in pair]
            elif name in _COMPARISONS:
                type_, value = _typed(wanted)
                if type_ == "bool":
                    raise ValueError(f"True and False have no order: {key!r} cannot use {name!r}")
                types.add(type_)
                sql += f" AND type = ? AND value {_COMPARISONS[name]} ?"
                params += [type_, value]
            else:
                choices = ", ".join(["in", *_COMPARISONS])
                raise ValueError(f"unknown comparison {name!r} for {key!r}; choose from: {choices}")
        if len(types) > 1:
            raise ValueError(f"{key!r} is compared with a number and with a text: nothing can fit")
        selects.append(sql)
    return " INTERSECT ".join(selects), tuple(params)


class MetadataStore:
    """The metadata of one collection, in a SQLite database in memory.

    Why SQLite: the condition can be on any key and is not known in advance, and it already has
    sorted tables, a planner that picks the right one, and transactions. It does no vector search.

    Why (key, type, value, id) rows and not one JSON text per vector: a JSON column has to be read
    and parsed for all N vectors, whatever the filter (20 ms for 100K, against 0.2 ms here for a
    filter that 1% pass).

    Complexity (N vectors with p keys each, m ids that fit):
        add, delete of B   O(B x p x log(Np))
        ids_where          O(log(Np) + m) per condition. In practice fetching the ids into Python
                           is what costs: ~0.2 us each
        memory             ~47 B per key of each vector (short texts)

    Threads: the methods that only read may run at the same time. They take turns with a lock,
    because Python's sqlite3 keeps one prepared statement per SQL text. Two threads that ask
    "rank < ?" with different numbers would share it, and one could put its number in before the
    other one's query has run: a wrong answer without an error. Changes need a lock around the
    whole collection, which is not made here.
    """

    def __init__(self) -> None:
        self._db = self._connect()
        self._set_up()
        for sql in _SCHEMA:
            self._db.execute(sql)

    @staticmethod
    def _connect() -> sqlite3.Connection:
        # Python's check would forbid every other thread, also one that waits for its turn.
        return sqlite3.connect(":memory:", check_same_thread=False)

    def _set_up(self) -> None:
        """What belongs to the open database, not to the saved bytes."""
        self._lock = threading.Lock()  # held by every method that reads, until it has all rows
        # Overwrite deleted rows with zeros. Otherwise their text would stay in memory and in
        # every saved file until something else happened to use the place.
        self._db.execute("PRAGMA secure_delete = ON")

    # --- changing ----------------------------------------------------------------------

    def transaction(self) -> AbstractContextManager:
        """`with store.transaction():` undoes every change made inside if anything raises."""
        return self._db

    def add(self, ids: ArrayLike, records: Sequence[Mapping[str, Any]]) -> None:
        """Store one record (a dict, which may be empty) per id. Call it inside a transaction.

        Raises ValueError for a bad id, key or value, or if an id has metadata already.
        """
        ids = _check_ids(ids).tolist()
        if not isinstance(records, Sequence | np.ndarray) or len(records) != len(ids):
            raise ValueError(f"metadata must be a list with one dict for each of {len(ids)} vectors")
        no_dict = [i for i, r in zip(ids, records, strict=True) if not isinstance(r, Mapping)]
        if no_dict:
            raise ValueError(f"the metadata of these ids is not a dict: {no_dict[:5]}")
        rows = []
        for vector_id, record in zip(ids, records, strict=True):
            for key, value in record.items():
                _check_key(key)
                try:
                    rows.append((key, *_typed(value), vector_id))
                except ValueError as error:
                    raise ValueError(f"metadata {key!r} of id {vector_id}: {error}") from None
        try:
            self._db.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", rows)
        except sqlite3.IntegrityError:
            raise ValueError("some of these ids are already in the store") from None

    def delete(self, ids: ArrayLike) -> None:
        """Forget these ids. An id without metadata is no error. Call it inside a transaction."""
        rows = [(vector_id,) for vector_id in _check_ids(ids).tolist()]
        self._db.executemany("DELETE FROM items WHERE id = ?", rows)

    # --- asking ------------------------------------------------------------------------

    def __len__(self) -> int:
        """Number of vectors that have metadata."""
        with self._lock:
            return self._db.execute("SELECT COUNT(DISTINCT id) FROM items").fetchone()[0]

    def get(self, vector_id: int) -> dict[str, str | int | float | bool]:
        """The metadata of one id, keys in alphabetical order; {} if it has none."""
        with self._lock:
            found = self._db.execute(
                "SELECT key, type, value FROM items WHERE id = ? ORDER BY key", (int(vector_id),)
            ).fetchall()
        return {key: bool(value) if type_ == "bool" else value for key, type_, value in found}

    def ids(self) -> np.ndarray:
        """Every id that has metadata, int64."""
        return self._fetch("SELECT DISTINCT id FROM items", ())

    def ids_where(self, where: Mapping[str, Any]) -> np.ndarray:
        """The ids that fit every condition (see the top of this file), int64, in no fixed order."""
        return self._fetch(*compile_filter(where))

    def _fetch(self, sql: str, params: tuple) -> np.ndarray:
        with self._lock:
            return np.fromiter((row[0] for row in self._db.execute(sql, params)), dtype=np.int64)

    # --- saving and loading ------------------------------------------------------------

    def to_bytes(self) -> np.ndarray:
        """The whole database as SQLite would write it to a file, as uint8: it is saved like the
        index's other arrays, so the same crash-safe steps protect it (vectorforge.persistence)."""
        with self._lock:
            return np.frombuffer(self._db.serialize(), dtype=np.uint8)

    @classmethod
    def from_bytes(cls, data: np.ndarray) -> Self:
        """The store that to_bytes described. Raises ValueError if the bytes are anything else.

        A database file can hold more than data: triggers and views are SQL that runs later. So
        the tables must be exactly the ones this class makes. integrity_check reads everything
        (~0.1 s for 100K vectors with 3 keys), so that damage shows here and not in a search.
        """
        if not data.tobytes().startswith(b"SQLite format 3\0"):
            raise ValueError("the metadata is no SQLite database")
        store = cls.__new__(cls)
        store._db = cls._connect()
        try:
            store._db.execute("PRAGMA trusted_schema = OFF")
            store._db.deserialize(data.tobytes())
            tables = [sql for (sql,) in store._db.execute("SELECT sql FROM sqlite_schema")]
            if sorted(map(str, tables)) != sorted(_SCHEMA):
                raise ValueError("the metadata has other tables than expected")
            problem = store._db.execute("PRAGMA integrity_check(1)").fetchone()[0]
            if problem != "ok":
                raise ValueError(f"the metadata is damaged: {problem}")
            store._db.execute("BEGIN IMMEDIATE")  # fails if the bytes say "read only"
            store._db.rollback()
        except sqlite3.Error as error:
            raise ValueError(f"the metadata cannot be read: {error}") from error
        store._set_up()
        return store
