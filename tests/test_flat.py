"""Tests for the Index interface and FlatIndex."""

import numpy as np
import pytest

from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.indexes.flat import FlatIndex
from vectorforge.metrics import distance
from vectorforge.topk import topk

METRICS = ["l2", "cosine", "dot"]

# The 2-D example solved by hand in the lesson: query q = (1, 1).
PAPER_IDS = [10, 11, 12, 13, 14]
PAPER_X = [[0, 0], [1, 0], [0, 2], [3, 3], [-1, -1]]


def paper_index(metric):
    index = FlatIndex(2, metric)
    index.build(PAPER_IDS, PAPER_X)
    return index


# --- PLAN check: a tiny 2-D dataset solved by hand ------------------------------------


@pytest.mark.parametrize(
    ("metric", "expected_ids", "expected_dists"),
    [
        ("l2", [11, 10, 12], [1, 2, 2]),  # tie at 2: lower row (id 10) first
        ("cosine", [13, 11, 12], [0, 1 - 1 / np.sqrt(2), 1 - 1 / np.sqrt(2)]),
        ("dot", [13, 12, 11], [-6, -2, -1]),
    ],
)
def test_paper_example(metric, expected_ids, expected_dists):
    ids, dists = paper_index(metric).search([1, 1], 3)
    assert ids.tolist() == expected_ids
    assert dists == pytest.approx(expected_dists, abs=1e-6)


def test_k_larger_than_n_is_padded():
    ids, dists = paper_index("l2").search([1, 1], 7)
    assert ids.tolist()[:5] == [11, 10, 12, 13, 14]
    assert ids.tolist()[5:] == [MISSING_ID, MISSING_ID]
    assert np.isinf(dists[5:]).all()


def test_zero_vector_under_cosine_is_unrelated():
    ids, dists = paper_index("cosine").search([1, 1], 5)
    assert dists[ids.tolist().index(10)] == pytest.approx(1)  # (0, 0): cos 0 -> distance 1


# --- FlatIndex == the general metrics + topk, on random data ------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_matches_metrics_distance_and_topk(metric):
    rng = np.random.default_rng(0)
    X = 3 * rng.standard_normal((500, 16)).astype(np.float32)  # not unit length
    Q = rng.standard_normal((20, 16)).astype(np.float32)
    ids = rng.choice(10_000, size=500, replace=False)
    index = FlatIndex(16, metric)
    index.build(ids, X)

    got_ids, got_dists = index.search_batch(Q, 10)
    rows, exp_dists = topk(distance(Q, X, metric), 10)  # on the ORIGINAL vectors
    assert np.array_equal(got_ids, ids[rows])
    assert np.allclose(got_dists, exp_dists, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("metric", METRICS)
def test_batch_equals_single_searches_for_any_chunk_size(metric):
    """Same ids for any chunk size. Distances agree only to float32 rounding (~1e-6):
    BLAS sums the same products in a different order for a 1-query and a 7-query
    multiply, and float addition is not associative, so the last bits can differ."""
    rng = np.random.default_rng(1)
    index = FlatIndex(8, metric)
    index.build(np.arange(300), rng.standard_normal((300, 8)))
    Q = rng.standard_normal((7, 8)).astype(np.float32)
    batch_ids, batch_dists = index.search_batch(Q, 5)
    for chunk_size in (1, 3, 7, 100):  # 3 does not divide 7: the last chunk is short
        ids, dists = index.search_batch(Q, 5, chunk_size=chunk_size)
        assert np.array_equal(ids, batch_ids)
        assert np.allclose(dists, batch_dists, rtol=1e-5, atol=1e-6)
    for i, q in enumerate(Q):
        ids, dists = index.search(q, 5)
        assert np.array_equal(ids, batch_ids[i])
        assert np.allclose(dists, batch_dists[i], rtol=1e-5, atol=1e-6)


# --- building -------------------------------------------------------------------------------


def test_build_replaces_and_add_appends():
    index = paper_index("l2")
    index.build([1, 2], [[0, 0], [5, 5]])  # replaces the 5 paper vectors
    assert len(index) == 2
    index.add([3], [[1, 1]])
    assert len(index) == 3
    assert index.search([1, 1], 1)[0].tolist() == [3]


def test_build_with_bad_data_keeps_the_old_contents():
    index = paper_index("l2")
    with pytest.raises(ValueError):
        index.build([1, 1], [[0, 0], [5, 5]])  # duplicate id
    assert len(index) == 5
    assert index.search([1, 1], 1)[0].tolist() == [11]


# --- edge cases and bad input ---------------------------------------------------------------


def test_empty_index_returns_only_padding():
    ids, dists = FlatIndex(2).search([1, 1], 3)
    assert ids.tolist() == [MISSING_ID] * 3
    assert np.isinf(dists).all()


def test_zero_queries_give_empty_results():
    ids, dists = paper_index("l2").search_batch(np.empty((0, 2)), 3)
    assert ids.shape == dists.shape == (0, 3)


def test_wrong_shapes_raise():
    index = paper_index("l2")
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.search([1, 1, 1], 3)
    with pytest.raises(ValueError, match=r"shape \(D,\)"):
        index.search([[1, 1]], 3)
    with pytest.raises(ValueError, match=r"shape \(Q, D\)"):
        index.search_batch([1, 1], 3)


def test_steps_20_and_21_are_not_built_yet():
    index = paper_index("l2")
    with pytest.raises(NotImplementedError, match="step 21"):
        index.delete([10])
    with pytest.raises(NotImplementedError, match="step 20"):
        index.save("somewhere")
    with pytest.raises(NotImplementedError, match="step 20"):
        FlatIndex.load("somewhere")


# --- the interface --------------------------------------------------------------------------


def test_incomplete_index_cannot_be_created():
    class HalfIndex(Index):
        def build(self, ids, vectors):
            pass

    with pytest.raises(TypeError, match="abstract"):
        HalfIndex()


def test_flat_index_is_an_index():
    assert isinstance(FlatIndex(2), Index)
