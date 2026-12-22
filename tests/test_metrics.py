"""Tests for vectorforge.metrics.

Each fast NumPy function is compared with a slow reference written as plain Python
loops in float64: too slow for real use, but simple enough to be obviously correct.
"""

import math

import numpy as np
import pytest

from vectorforge.metrics import (
    cosine_similarity,
    distance,
    dot_product,
    l2_norms,
    normalize,
    squared_euclidean,
)

# float32 keeps ~7 significant digits, so compare with a small tolerance, not ==.
TOL = {"rtol": 1e-4, "atol": 1e-4}


# --- slow, obviously-correct references (one pair of vectors at a time) ------------


def ref_dot(q, x):
    return sum(float(a) * float(b) for a, b in zip(q, x, strict=True))


def ref_norm(x):
    return math.sqrt(ref_dot(x, x))


def ref_cosine(q, x):
    nq, nx = ref_norm(q), ref_norm(x)
    return 0.0 if nq == 0 or nx == 0 else ref_dot(q, x) / (nq * nx)


def ref_sq_l2(q, x):
    return sum((float(a) - float(b)) ** 2 for a, b in zip(q, x, strict=True))


def ref_all_pairs(ref, Q, X):
    """Apply a one-pair reference to every (query, stored vector) pair -> (Q, N)."""
    return np.array([[ref(q, x) for x in X] for q in Q])


@pytest.fixture
def data():
    """4 queries and 50 stored vectors in 16-D, from a fixed seed (reproducible)."""
    rng = np.random.default_rng(0)
    Q = rng.standard_normal((4, 16)).astype(np.float32)
    X = rng.standard_normal((50, 16)).astype(np.float32)
    return Q, X


# --- the worked example from the lesson: q = (1, 2), x = (3, 1) ---------------------


def test_paper_example():
    q, X = [1, 2], [[3, 1]]
    assert dot_product(q, X) == pytest.approx([5])
    assert squared_euclidean(q, X) == pytest.approx([5])
    assert cosine_similarity(q, X) == pytest.approx([1 / math.sqrt(2)])  # cos 45 degrees
    assert l2_norms(q) == pytest.approx(math.sqrt(5))


def test_cosine_identical_orthogonal_opposite():
    X = [[1, 0], [5, 0], [0, 1], [-1, 0]]  # same, same direction but longer, 90 deg, 180 deg
    assert cosine_similarity([1, 0], X) == pytest.approx([1, 1, 0, -1])


# --- fast functions == slow references, for one query and for a batch --------------


@pytest.mark.parametrize(
    ("fast", "ref"),
    [(dot_product, ref_dot), (cosine_similarity, ref_cosine), (squared_euclidean, ref_sq_l2)],
)
def test_matches_slow_reference(data, fast, ref):
    Q, X = data
    expected = ref_all_pairs(ref, Q, X)

    one = fast(Q[0], X)  # one query: (D,) -> (N,)
    assert one.shape == (50,)
    assert one.dtype == np.float32
    assert np.allclose(one, expected[0], **TOL)

    batch = fast(Q, X)  # batch: (Q, D) -> (Q, N)
    assert batch.shape == (4, 50)
    assert np.allclose(batch, expected, **TOL)


def test_l2_norms_matches_reference(data):
    _, X = data
    assert np.allclose(l2_norms(X), [ref_norm(x) for x in X], **TOL)


# --- normalize and zero vectors ------------------------------------------------------


def test_normalize_gives_unit_length_and_keeps_input(data):
    _, X = data
    before = X.copy()
    U = normalize(X)
    assert np.allclose(l2_norms(U), 1, **TOL)
    assert np.array_equal(X, before)  # the caller's array was not modified


def test_zero_vector_never_produces_nan():
    U = normalize([[3, 4], [0, 0]])
    assert np.allclose(U, [[0.6, 0.8], [0, 0]])
    assert not np.isnan(U).any()
    assert cosine_similarity([1, 0], [[0, 0]]) == pytest.approx([0])
    assert cosine_similarity([0, 0], [[1, 0]]) == pytest.approx([0])


# --- squared Euclidean: rounding and precomputed norms ------------------------------


def test_squared_euclidean_never_negative():
    # Near-duplicates of a large-valued vector: the expansion cancels badly in float32
    # (it gave -16 before clipping). Distances must still never be negative.
    rng = np.random.default_rng(0)
    q = (1000 + rng.random(128)).astype(np.float32)
    X = (q + rng.normal(0, 0.01, (6, 128))).astype(np.float32)
    assert (squared_euclidean(q, X) >= 0).all()
    assert (squared_euclidean(X, X) >= 0).all()  # every vector against itself too


def test_precomputed_sq_norms_give_same_result(data):
    Q, X = data
    sq = l2_norms(X) ** 2
    assert np.allclose(squared_euclidean(Q, X, x_sq_norms=sq), squared_euclidean(Q, X), **TOL)
    with pytest.raises(ValueError):
        squared_euclidean(Q, X, x_sq_norms=sq[:-1])  # wrong length


# --- distance(): smaller = more similar ----------------------------------------------


def test_distance_converts_each_metric(data):
    Q, X = data
    assert np.allclose(distance(Q, X, "l2"), squared_euclidean(Q, X), **TOL)
    assert np.allclose(distance(Q, X, "cosine"), 1 - cosine_similarity(Q, X), **TOL)
    assert np.allclose(distance(Q, X, "dot"), -dot_product(Q, X), **TOL)


def test_unknown_metric_raises(data):
    Q, X = data
    with pytest.raises(ValueError, match="unknown metric"):
        distance(Q, X, "manhattan")


# --- bad shapes fail loudly ----------------------------------------------------------


@pytest.mark.parametrize(
    "func",
    [dot_product, cosine_similarity, squared_euclidean, lambda q, X: distance(q, X, "l2")],
)
def test_bad_shapes_raise(func):
    with pytest.raises(ValueError, match="dimension mismatch"):
        func(np.ones(3), np.ones((5, 4)))  # D = 3 vs D = 4
    with pytest.raises(ValueError, match=r"X must have shape \(N, D\)"):
        func(np.ones(4), np.ones(4))  # X is a single vector, not a matrix


# --- score convention (step 6): smaller = more similar, for every metric -------------


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_argmin_finds_planted_nearest(metric):
    """Hide one clearly best vector per query at a random row; argmin must find each one."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((1000, 32)).astype(np.float32)
    Q = rng.standard_normal((5, 32)).astype(np.float32)
    rows = rng.choice(len(X), size=len(Q), replace=False)  # where each winner is hidden
    for q, row in zip(Q, rows, strict=True):
        if metric == "l2":
            X[row] = q + rng.normal(0, 0.01, 32)  # almost the same point
        elif metric == "cosine":
            X[row] = 5 * q  # same direction, 5x longer: only direction counts
        else:
            X[row] = 10 * q  # same direction, much longer: the biggest q . x

    assert np.array_equal(distance(Q, X, metric).argmin(axis=1), rows)  # batch
    assert distance(Q[0], X, metric).argmin() == rows[0]  # single query


def test_distance_ranks_like_similarity(data):
    """Each conversion reverses (or keeps) the order exactly, so the winner is unchanged.

    Compared with the slow references, so this does not just check our code against itself.
    """
    Q, X = data
    best_cos = ref_all_pairs(ref_cosine, Q, X).argmax(axis=1)  # biggest similarity
    best_dot = ref_all_pairs(ref_dot, Q, X).argmax(axis=1)
    best_l2 = np.sqrt(ref_all_pairs(ref_sq_l2, Q, X)).argmin(axis=1)  # true distance, with sqrt
    assert np.array_equal(distance(Q, X, "cosine").argmin(axis=1), best_cos)
    assert np.array_equal(distance(Q, X, "dot").argmin(axis=1), best_dot)
    assert np.array_equal(distance(Q, X, "l2").argmin(axis=1), best_l2)  # sqrt skipped


def test_l2_and_cosine_agree_on_unit_vectors(data):
    """For unit vectors ||q - x||^2 = 1 - 2 cos + 1 = 2 (1 - cos): identical rankings."""
    # The lesson's example: q = (1, 0), x = (0.6, 0.8) -> 0.16 + 0.64 = 0.8 = 2 * (1 - 0.6)
    assert distance([1, 0], [[0.6, 0.8]], "l2") == pytest.approx([0.8])
    assert distance([1, 0], [[0.6, 0.8]], "cosine") == pytest.approx([0.4])

    Q, X = (normalize(a) for a in data)
    l2, cos = distance(Q, X, "l2"), distance(Q, X, "cosine")
    assert np.allclose(l2, 2 * cos, **TOL)
    assert np.array_equal(l2.argmin(axis=1), cos.argmin(axis=1))


def test_dot_prefers_longer_vectors():
    """The dot product is not a true distance: a longer vector beats an identical one.

    Searching for the biggest dot product is MIPS (maximum inner product search). This
    test pins the behaviour down so nobody "fixes" it by accident.
    """
    q, X = [1, 0], [[1, 0], [2, 0]]
    assert distance(q, X, "dot").argmin() == 1  # (2, 0) wins over the identical (1, 0)
    assert distance(q, X, "cosine") == pytest.approx([0, 0])  # cosine: a tie, length ignored
