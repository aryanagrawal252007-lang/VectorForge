"""Tests for vectorforge.store.VectorStore."""

import numpy as np
import pytest

from vectorforge.metrics import l2_norms, squared_euclidean
from vectorforge.store import VectorStore

D = 16


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def random_vectors(rng, n, d=D):
    return rng.standard_normal((n, d)).astype(np.float32)


# --- PLAN check: 10K one-by-one inserts == one batch insert --------------------------


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_one_by_one_equals_one_batch(rng, metric):
    X = random_vectors(rng, 10_000)
    ids = rng.choice(1_000_000, size=10_000, replace=False)  # arbitrary ids, not 0..N-1

    one_by_one = VectorStore(D, metric, initial_capacity=1)  # forces 14 doublings
    for vector_id, x in zip(ids, X, strict=True):
        one_by_one.add(vector_id, x)
    batch = VectorStore(D, metric)
    batch.add_batch(ids, X)

    assert len(one_by_one) == len(batch) == 10_000
    assert np.array_equal(one_by_one.vectors, batch.vectors)
    assert np.array_equal(one_by_one.row_to_id, batch.row_to_id)
    assert np.array_equal(one_by_one.sq_norms, batch.sq_norms)


# --- growth ---------------------------------------------------------------------------


def test_capacity_doubles_when_full(rng):
    store = VectorStore(D, initial_capacity=1)
    capacities = []
    for vector_id, x in enumerate(random_vectors(rng, 9)):
        store.add(vector_id, x)
        capacities.append(store.capacity)
    assert capacities == [1, 2, 4, 4, 8, 8, 8, 8, 16]  # the table from the lesson


def test_one_big_batch_grows_to_exact_size(rng):
    store = VectorStore(D, initial_capacity=4)
    store.add_batch(np.arange(1000), random_vectors(rng, 1000))
    assert store.capacity == 1000  # no 2x spare room for a single big batch


def test_empty_batch_is_allowed():
    store = VectorStore(D)
    assert store.add_batch([], np.empty((0, D))).tolist() == []
    assert len(store) == 0


# --- bad input is rejected and leaves the store unchanged -----------------------------


@pytest.fixture
def store_with_5(rng):
    store = VectorStore(D)
    store.add_batch(np.arange(5), random_vectors(rng, 5))  # ids 0..4
    return store


GOOD = np.ones((1, D))


@pytest.mark.parametrize(
    ("ids", "vectors", "message"),
    [
        ([10], np.ones((1, D + 1)), "shape"),  # wrong dimension
        ([10, 11], GOOD, "one id per vector"),  # 2 ids, 1 vector
        ([3], GOOD, "already in the store"),  # duplicate of a stored id
        ([10, 10], np.ones((2, D)), "more than once"),  # duplicate inside the batch
        ([-1], GOOD, "non-negative"),  # -1 is reserved
        ([1.5], GOOD, "integers"),  # not an integer
        ([10], np.full((1, D), np.nan), "NaN"),
        ([10], np.full((1, D), np.inf), "NaN or infinity"),
        ([10, 11, 3], np.ones((3, D)), "already in the store"),  # bad id at the end
    ],
    ids=[
        "wrong-dim", "count-mismatch", "existing-id", "duplicate-in-batch", "negative-id",
        "float-id", "nan", "inf", "bad-id-last",
    ],
)
def test_bad_batch_is_rejected_atomically(store_with_5, ids, vectors, message):
    with pytest.raises(ValueError, match=message):
        store_with_5.add_batch(ids, vectors)
    assert len(store_with_5) == 5  # nothing was added...
    assert 10 not in store_with_5  # ...not even the valid ids before the bad one


def test_add_with_wrong_dim_raises(store_with_5):
    with pytest.raises(ValueError, match="shape"):
        store_with_5.add(10, np.ones(D - 1))
    assert len(store_with_5) == 5


@pytest.mark.parametrize(
    "kwargs", [{"dim": 0}, {"dim": True}, {"dim": 4, "metric": "cosin"}, {"dim": 4, "initial_capacity": 0}]
)
def test_bad_constructor_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        VectorStore(**kwargs)


# --- per-metric storage -----------------------------------------------------------------


def test_cosine_store_normalises_on_insert_without_changing_input(rng):
    X = 7 * random_vectors(rng, 50)
    before = X.copy()
    store = VectorStore(D, "cosine")
    store.add_batch(np.arange(50), X)
    assert np.allclose(l2_norms(store.vectors), 1, atol=1e-6)
    assert np.array_equal(X, before)  # the caller's array is untouched


def test_l2_store_keeps_vectors_as_given(rng):
    X = random_vectors(rng, 50)
    store = VectorStore(D, "l2")
    store.add_batch(np.arange(50), X)
    assert np.array_equal(store.vectors, X)


def test_stored_sq_norms_give_same_l2_distances(rng):
    store = VectorStore(D)
    store.add_batch(np.arange(100), random_vectors(rng, 100))
    Q = random_vectors(rng, 3)
    with_stored = squared_euclidean(Q, store.vectors, x_sq_norms=store.sq_norms)
    assert np.array_equal(with_stored, squared_euclidean(Q, store.vectors))  # bit-for-bit


# --- ids, rows, views -------------------------------------------------------------------


def test_ids_and_rows_round_trip(rng):
    X = random_vectors(rng, 3)
    store = VectorStore(D)
    rows = store.add_batch([42, 7, 99], X)  # the example from the lesson
    assert rows.tolist() == [0, 1, 2]
    assert store.row_of(99) == 2
    assert np.array_equal(store.get(7), X[1])
    assert store.row_to_id[[2, 0]].tolist() == [99, 42]  # search rows -> user ids
    assert 42 in store and 5 not in store
    with pytest.raises(KeyError, match="not in the store"):
        store.row_of(5)


def test_views_are_read_only_and_get_returns_a_copy(rng):
    store = VectorStore(D)
    store.add_batch([0, 1], rng.standard_normal((2, D)))  # float64 input
    assert store.vectors.dtype == np.float32
    for view in (store.vectors, store.sq_norms, store.row_to_id):
        with pytest.raises(ValueError, match="read-only"):
            view[0] = 1
    v = store.get(0)
    v[:] = 0  # changing the copy...
    assert store.vectors[0].any()  # ...does not change the store


def test_nbytes_counts_arrays_at_capacity_plus_the_id_dict():
    store = VectorStore(4, initial_capacity=8)
    empty = store.nbytes
    assert empty >= 8 * (4 * 4 + 4 + 8)  # vectors + norm + id for 8 allocated rows
    store.add_batch(np.arange(3), np.ones((3, 4)))
    assert store.nbytes > empty  # same arrays (capacity 8), but the dict grew
    store.add_batch(np.arange(3, 20), np.ones((17, 4)))  # forces growth to capacity 20
    assert store.nbytes >= 20 * (4 * 4 + 4 + 8) + 64 * 20
