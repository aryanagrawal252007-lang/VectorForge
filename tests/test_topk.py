"""Tests for vectorforge.topk."""

import numpy as np
import pytest

from vectorforge.topk import _SMALL_N, topk

BIG = 5 * _SMALL_N  # rows this long take the argpartition path, not the small-N fast path


def expected(scores, k):
    """The slow, obviously correct answer: stable full sort (ties -> lower index), then cut."""
    scores = np.asarray(scores)
    idx = np.argsort(scores, axis=-1, kind="stable")[..., :k]
    return idx, np.take_along_axis(scores, idx, axis=-1)


# --- worked examples --------------------------------------------------------------------


def test_walkthrough_example():
    idx, vals = topk([2, 5, 3, 1, 7, 6], 3)  # the quickselect example done by hand
    assert idx.tolist() == [3, 0, 2]
    assert vals.tolist() == [1, 2, 3]


def test_ties_go_to_the_lower_index():
    assert topk([5, 1, 5, 5], 2)[0].tolist() == [1, 0]  # 5 is at 0, 2, 3: index 0 wins
    assert topk([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], 3)[0].tolist() == [3, 0, 1]


# --- PLAN check: equals argsort(scores)[:k], including ties and K > N -------------------


@pytest.mark.parametrize("n", [1, 2, 10, 1000, 100_000])
@pytest.mark.parametrize("k", [1, 3, 10, 100])
@pytest.mark.parametrize("values", ["distinct", "heavy-ties"])
def test_matches_stable_full_sort(n, k, values):
    rng = np.random.default_rng(1000 * n + k)
    if values == "distinct":
        scores = rng.random(n).astype(np.float32)
    else:
        scores = rng.integers(0, 5, n)  # only 5 different values: ties at almost every cut
    idx, vals = topk(scores, k)
    exp_idx, exp_vals = expected(scores, k)
    assert np.array_equal(idx, exp_idx)
    assert np.array_equal(vals, exp_vals)


@pytest.mark.parametrize("values", ["distinct", "heavy-ties"])
def test_does_not_rely_on_argpartition_order(monkeypatch, values):
    """NumPy promises only a partition: position k-1 is right, everything before it is
    smaller, in no particular order. This NumPy often returns the front already sorted,
    which hid a missing sort step. Simulate a NumPy that shuffles the front (still a valid
    partition): topk must still return the right answer, sorted."""
    real_argpartition = np.argpartition
    shuffle_rng = np.random.default_rng(7)

    def shuffled_argpartition(a, kth, axis=-1, **kwargs):
        out = real_argpartition(a, kth, axis=axis, **kwargs)
        out[..., :kth] = shuffle_rng.permuted(out[..., :kth], axis=-1)  # keep position kth
        return out

    monkeypatch.setattr(np, "argpartition", shuffled_argpartition)
    rng = np.random.default_rng(3)
    if values == "distinct":
        S = rng.random((4, BIG)).astype(np.float32)
    else:
        S = rng.integers(0, 5, (4, BIG))
    for k in (2, 10, 100):
        assert np.array_equal(topk(S, k)[0], expected(S, k)[0])


@pytest.mark.parametrize("n", [_SMALL_N - 1, _SMALL_N, _SMALL_N + 1])
@pytest.mark.parametrize("values", ["distinct", "heavy-ties"])
def test_both_sides_of_the_small_n_threshold_agree(n, values):
    """The fast path (one small row: stable sort) and the argpartition path (batches and
    long rows) must give the same answer."""
    rng = np.random.default_rng(n)
    S = rng.random((3, n)).astype(np.float32) if values == "distinct" else rng.integers(0, 5, (3, n))
    for k in (1, 10, 100):
        assert np.array_equal(topk(S, k)[0], expected(S, k)[0])  # batch: partition path
        for row in S:  # single rows: fast path when n <= _SMALL_N
            assert np.array_equal(topk(row, k)[0], expected(row, k)[0])


def test_k_larger_than_n_returns_everything_sorted():
    idx, vals = topk([3.0, 1.0, 2.0], 10)
    assert idx.tolist() == [1, 2, 0]
    assert vals.tolist() == [1.0, 2.0, 3.0]


# --- batches -----------------------------------------------------------------------------


def test_batch_rows_match_single_rows():
    rng = np.random.default_rng(1)
    S = rng.integers(0, 20, (8, BIG)).astype(np.float32)  # ties in every row
    idx, vals = topk(S, 10)
    assert idx.shape == vals.shape == (8, 10)
    for r in range(8):
        row_idx, row_vals = topk(S[r], 10)
        assert np.array_equal(idx[r], row_idx)
        assert np.array_equal(vals[r], row_vals)
    assert np.array_equal(idx, expected(S, 10)[0])


# --- edge cases and bad input -------------------------------------------------------------


def test_k_zero_and_empty_scores():
    assert topk([3.0, 1.0], 0)[0].shape == (0,)
    assert topk(np.empty(0), 5)[0].shape == (0,)
    assert topk(np.ones((4, 7)), 0)[0].shape == (4, 0)


def test_indices_are_int64():
    assert topk(np.random.default_rng(0).random(50), 5)[0].dtype == np.int64


@pytest.mark.parametrize("bad_k", [-1, 2.5, True, "3"])
def test_bad_k_raises(bad_k):
    with pytest.raises(ValueError, match="k must be"):
        topk([1.0, 2.0], bad_k)


def test_bad_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        topk(np.ones((2, 2, 2)), 1)
