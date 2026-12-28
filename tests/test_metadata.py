"""The metadata table: which values are equal, which filters are refused, and that nothing a user
writes is ever run as SQL."""

import sqlite3

import numpy as np
import pytest

from vectorforge.metadata import MetadataStore


def store_of(*records):
    store = MetadataStore()
    with store.transaction():
        store.add(range(len(records)), list(records))
    return store


def fits(store, where):
    return sorted(store.ids_where(where).tolist())


# --- the rules for comparing ----------------------------------------------------------------

YEARS = store_of(
    {"year": 2023}, {"year": "2023"}, {"year": 2023.0}, {"year": True}, {"year": 1}, {"other": 2023}, {}
)  # fmt: skip


@pytest.mark.parametrize(
    ("condition", "want"),
    [
        (2023, [0, 2]),  # a number: not the text, and 2023.0 is the same number
        (2023.0, [0, 2]),
        (np.int64(2023), [0, 2]),  # NumPy's numbers are numbers
        (np.float32(2023), [0, 2]),
        ("2023", [1]),
        (True, [3]),  # not 1
        (np.True_, [3]),
        (1, [4]),  # not True
        (False, []),
        ({"in": [2023, "2023"]}, [0, 1, 2]),
        ({"in": [True, 1]}, [3, 4]),
        ({"in": np.array([1, 2023])}, [0, 2, 4]),
        ({"in": []}, []),
        ({"gte": 1}, [0, 2, 4]),  # neither "2023" nor True, which SQLite alone would include
        ({"gt": 1}, [0, 2]),
        ({"lt": 2023}, [4]),
        ({"lte": 2023.5}, [0, 2, 4]),
        ({"gte": "2"}, [1]),  # texts only compare with texts
        ({"gte": 2000, "in": [2023, 1]}, [0, 2]),  # every comparison must fit
    ],
)
def test_what_fits_a_condition(condition, want):
    assert fits(YEARS, {"year": condition}) == want


def test_a_missing_key_fits_nothing():
    """Ids 5 and 6 have no year, so no condition on it finds them, and a key that nobody has
    finds nobody. It is no error: the store cannot know which keys will come later."""
    everything = {"in": [2023, "2023", True, 1]}
    assert fits(YEARS, {"year": everything}) == [0, 1, 2, 3, 4]
    assert fits(YEARS, {"yeer": 2023}) == []


def test_all_keys_must_fit():
    store = store_of({"a": 1, "b": "x"}, {"a": 1, "b": "y"}, {"a": 2, "b": "x"}, {"a": 1})
    assert fits(store, {"a": 1, "b": "x"}) == [0]
    assert fits(store, {"a": {"gte": 1}, "b": {"in": ["x", "y"]}}) == [0, 1, 2]


def test_texts_are_exact_and_in_code_point_order():
    store = store_of({"t": "cs.CL"}, {"t": "CS.cl"}, {"t": "2024-01-31"}, {"t": "2023-12-01"}, {"t": "é"})
    assert fits(store, {"t": "cs.CL"}) == [0]
    assert fits(store, {"t": {"gte": "2024-01-01", "lt": "2025"}}) == [2]
    assert fits(store, {"t": "é"}) == [4]


def test_large_numbers_are_not_rounded():
    """2**53 + 1 has no float of its own. As a float it would equal 2**53."""
    store = store_of({"n": 2**53}, {"n": 2**53 + 1}, {"n": 2**63 - 1})
    assert fits(store, {"n": 2**53 + 1}) == [1]
    assert fits(store, {"n": {"gt": 2**53}}) == [1, 2]


# --- what is refused -------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), 2**63, [1], {"a": 1}, b"x", 1j])
def test_values_that_cannot_be_compared_are_refused(value):
    store = store_of({"a": 1})
    with pytest.raises(ValueError, match="metadata 'b' of id 7: a value must be"), store.transaction():
        store.add([7], [{"a": 1, "b": value}])
    assert store.get(7) == {}
    if not isinstance(value, dict):  # as a condition, a dict means comparisons
        with pytest.raises(ValueError, match="a value must be"):
            store.ids_where({"a": value})


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ({}, "at least one condition"),
        ("year = 2023", "a filter is a dict"),
        ({"": 1}, "non-empty text"),
        ({3: 1}, "non-empty text"),
        ({"a": {}}, "is empty"),
        ({"a": {"ne": 1}}, "unknown comparison 'ne'.*in, gt, gte, lt, lte"),
        ({"a": {"> 0 OR 1 = 1 --": 1}}, "unknown comparison"),
        ({"a": {"gt": True}}, "have no order"),
        ({"a": {"gte": 1, "lt": "2"}}, "with a number and with a text"),
        ({"a": {"in": "abc"}}, "needs a list"),
        ({"a": {"in": 5}}, "needs a list"),
        ({"a": {"in": range(10_001)}}, "at most 10,000"),
    ],
)
def test_filters_that_make_no_sense_are_refused(where, message):
    with pytest.raises(ValueError, match=message):
        store_of({"a": 1}).ids_where(where)


@pytest.mark.parametrize("records", [{"a": 1}, "ab", [{}], [{}, {}, {}], [{}, None], 5])
def test_there_must_be_one_dict_per_vector(records):
    store = MetadataStore()
    with pytest.raises(ValueError, match="one dict for each|not a dict"), store.transaction():
        store.add([1, 2], records)
    assert len(store) == 0


NASTY = ["'; DROP TABLE items; --", "' OR '1'='1", '" OR 1=1 --', "?", ":a", "%", "\\", "a\x00b", "; DELETE"]


@pytest.mark.parametrize("text", NASTY)
def test_sql_in_keys_and_values_is_only_text(text):
    store = store_of({"a": "x"}, {"a": text}, {text: "x"})
    assert fits(store, {"a": text}) == [1]
    assert fits(store, {text: "x"}) == [2]
    assert fits(store, {"a": {"in": [text, "nothing"]}}) == [1]
    assert fits(store, {"a": {"gte": text, "lte": text}}) == [1]
    assert store.get(1) == {"a": text}
    assert len(store) == 3  # the table is still there, with everything in it


# --- changing ----------------------------------------------------------------------------------


def test_get_gives_back_what_was_added():
    record = {"title": "HNSW", "year": 2016, "score": 0.5, "open": True, "closed": False}
    store = store_of(record, {})
    assert store.get(0) == record
    assert {key: type(value) for key, value in store.get(0).items()} == {
        key: type(value) for key, value in record.items()
    }
    assert store.get(1) == store.get(99) == {}
    assert len(store) == 1  # a vector with an empty dict has no metadata
    assert store.ids().tolist() == [0]


def test_a_failed_batch_changes_nothing():
    store = store_of({"a": 1})
    for ids, records in (
        ([1, 0], [{"a": 5}, {"a": 6}]),  # id 0 is taken
        ([1, 1], [{"a": 5}, {"a": 6}]),  # id 1 twice
        ([1, 2], [{"a": 5}, {"a": "\ud800"}]),  # half a character: SQLite cannot store it
    ):
        with pytest.raises(ValueError), store.transaction():
            store.add(ids, records)
        assert store.ids().tolist() == [0]
        assert store.get(0) == {"a": 1}


def test_deleted_text_is_gone_from_the_bytes():
    store = store_of({"note": "secret-words"}, {"note": "other"})
    assert b"secret-words" in store.to_bytes().tobytes()
    with store.transaction():
        store.delete([0, 12345])  # an id without metadata is no error
    assert b"secret-words" not in store.to_bytes().tobytes()
    again = MetadataStore.from_bytes(store.to_bytes())
    with again.transaction():
        again.add([5], [{"note": "secret-words"}])
        again.delete([5])
    assert b"secret-words" not in again.to_bytes().tobytes()  # after loading too


# --- bytes ------------------------------------------------------------------------------------------


def test_from_bytes_gives_the_same_store_and_can_go_on():
    store = MetadataStore.from_bytes(YEARS.to_bytes())
    assert fits(store, {"year": 2023}) == [0, 2]
    assert store.get(3) == {"year": True}
    with store.transaction():
        store.add(range(100, 5_000), [{"year": 1999}] * 4_900)  # it can grow
    assert len(store.ids_where({"year": 1999})) == 4_900


def test_other_databases_are_refused():
    """A trigger is SQL that runs when a row changes: a file from elsewhere could hide one."""
    db = sqlite3.connect(":memory:")
    db.deserialize(YEARS.to_bytes().tobytes())
    db.execute("CREATE TRIGGER t AFTER INSERT ON items BEGIN DELETE FROM items; END")
    other = sqlite3.connect(":memory:")
    other.execute("CREATE TABLE items (id)")
    for data in (db.serialize(), other.serialize(), b"", b"not a database" * 100):
        with pytest.raises(ValueError, match="metadata"):
            MetadataStore.from_bytes(np.frombuffer(data, dtype=np.uint8))


def test_damaged_bytes_never_crash():
    good = store_of(*({"k": f"value {i}", "n": i} for i in range(300))).to_bytes()
    rng = np.random.default_rng(0)
    refused = 0
    for _ in range(300):
        bad = good.copy()
        where = rng.integers(0, len(bad), rng.integers(1, 20))
        bad[where] = rng.integers(0, 256, len(where))
        bad = bad[: rng.integers(1, len(bad))] if rng.random() < 0.3 else bad
        try:
            store = MetadataStore.from_bytes(bad)
            store.ids_where({"n": {"gte": 100}})
            store.get(5)
        except ValueError:
            refused += 1
    assert refused > 50  # the others hit unused places or changed a letter of a value
