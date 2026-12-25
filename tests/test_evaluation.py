"""Tests for the evaluation harness: ground truth, recall, latency, result rows."""

import csv
import math

import numpy as np
import pytest

from vectorforge import evaluation
from vectorforge.datasets import Dataset, make_clustered, make_random
from vectorforge.evaluation import (
    ROW_FIELDS,
    add_speedup,
    build_index,
    evaluate,
    fingerprint,
    ground_truth,
    latency_stats,
    measure,
    recall_at_k,
    save_csv,
    time_ms,
    time_queries,
)
from vectorforge.indexes.flat import FlatIndex

PAPER = Dataset("paper", [[0, 0], [1, 0], [0, 2], [3, 3], [-1, -1]], [[1, 1]])

# --- recall ------------------------------------------------------------------------------


def test_recall_lesson_example():
    # true top-3 {4, 7, 1}, the index found {4, 1, 9}: 2 of 3
    assert recall_at_k([[4, 1, 9]], [[4, 7, 1]], k=3) == pytest.approx(2 / 3)


def test_recall_is_the_mean_over_queries_and_ignores_order():
    found = [[1, 2], [5, 6]]
    true = [[2, 1], [6, 9]]  # query 0: both found (other order); query 1: one of two
    assert recall_at_k(found, true, k=2) == pytest.approx((1 + 0.5) / 2)


def test_recall_only_looks_at_the_first_k_columns():
    found = [[1, 9, 2]]  # 2 is found, but only at position 3
    true = [[1, 2, 3]]
    assert recall_at_k(found, true, k=2) == 0.5  # top-2: true {1, 2}, found {1, 9}


def test_padding_is_never_a_hit_and_n_below_k_uses_n():
    # N = 2 vectors: ground truth has 2 ids, the index padded k = 3 with -1
    assert recall_at_k([[5, 3, -1]], [[3, 5]], k=3) == 1.0
    assert recall_at_k([[-1, -1, -1]], [[-1, -1, -1]], k=3) == 0.0


def test_repeating_an_id_cannot_push_recall_above_one():
    assert recall_at_k([[1, 1]], [[1, 2]], k=2) == 0.5


@pytest.mark.parametrize(
    ("found", "true", "k"),
    [([[1]], [[1]], 0), ([[1], [2]], [[1]], 1), (np.empty((0, 1)), np.empty((0, 1)), 1)],
    ids=["k=0", "query-count-mismatch", "no-queries"],
)
def test_bad_recall_input(found, true, k):
    with pytest.raises(ValueError):
        recall_at_k(found, true, k)


# --- latency -----------------------------------------------------------------------------


def test_latency_lesson_example():
    stats = latency_stats([1.0] * 90 + [10.0] * 10)
    assert stats["mean_ms"] == pytest.approx(1.9)
    assert stats["p95_ms"] == pytest.approx(10.0)
    assert stats["qps"] == pytest.approx(1000 / 1.9)


def test_latency_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        latency_stats([])


def test_timers_return_one_time_per_run():
    calls = []
    assert len(time_ms(calls.append, 1, repeats=4)) == 4
    assert len(calls) == 5  # one warm-up + 4 timed
    index = FlatIndex(2)
    index.build(np.arange(5), PAPER.vectors)
    times = time_queries(index, np.zeros((6, 2), dtype=np.float32), k=2)
    assert len(times) == 6 and min(times) > 0
    assert time_queries(index, np.zeros((0, 2), dtype=np.float32), k=2) == []


# --- ground truth ------------------------------------------------------------------------


def test_ground_truth_paper_example():
    ids, dists = ground_truth(PAPER, k=5)
    assert ids.tolist() == [[1, 0, 2, 3, 4]]  # ties (2, 2) and (8, 8): lower row first
    assert dists.tolist() == [[1, 2, 2, 8, 8]]


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_ground_truth_breaks_ties_by_lower_row(metric):
    """3000 copies of 3 distinct points: every distance is a 1000-way tie."""
    points = np.tile([[1, 0], [0, 1], [-1, -1]], (1000, 1)).astype(np.float32)
    ids, _ = ground_truth(Dataset("ties", points, [[0.9, 0.1]], metric), k=50)
    best = np.flatnonzero(np.all(points == points[ids[0, 0]], axis=1))  # rows of the winner
    assert ids[0].tolist() == best[:50].tolist()


def test_ground_truth_with_k_above_n_returns_all_n():
    ids, dists = ground_truth(PAPER, k=100)
    assert ids.shape == dists.shape == (1, 5)


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_ground_truth_chunks_agree_with_one_big_sort(metric, monkeypatch):
    """Same ids; distances equal up to float32 rounding, because BLAS sums the products of a
    4-query and a 25-query matrix multiply in a different order (as in test_flat.py)."""
    ds = make_random(300, 8, n_queries=25, metric=metric)
    whole = ground_truth(ds, k=10)
    monkeypatch.setattr(evaluation, "_CHUNK_BYTES", 12 * 300 * 4)  # 4 queries per chunk
    chunked = ground_truth(ds, k=10)
    assert np.array_equal(whole[0], chunked[0])
    np.testing.assert_allclose(whole[1], chunked[1], rtol=1e-5, atol=1e-6)


def test_cache_is_written_once_then_read(tmp_path, monkeypatch):
    ds = make_random(200, 4, n_queries=10)
    first = ground_truth(ds, k=20, cache_dir=tmp_path)
    files = list(tmp_path.iterdir())
    assert [f.name for f in files] == [f"gt-{fingerprint(ds, 20)}.npz"]  # no .tmp left over

    def no_computing(*args, **kwargs):
        raise AssertionError("ground truth was recomputed instead of read from the cache")

    monkeypatch.setattr(evaluation, "distance", no_computing)
    second = ground_truth(ds, k=20, cache_dir=tmp_path)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


def test_fingerprint_follows_the_data_not_the_name():
    ds = make_random(50, 4, n_queries=3)
    changed = ds.vectors.copy()
    changed[17, 2] += 1e-3
    same_name_other_data = Dataset(ds.name, changed, ds.queries)
    other_name_same_data = Dataset("renamed", ds.vectors, ds.queries)
    other_queries = Dataset(ds.name, ds.vectors, ds.queries + 1e-3)
    assert fingerprint(ds, 10) != fingerprint(same_name_other_data, 10)
    assert fingerprint(ds, 10) != fingerprint(other_queries, 10)
    assert fingerprint(ds, 10) == fingerprint(other_name_same_data, 10)
    assert fingerprint(ds, 10) != fingerprint(ds, 20)
    assert fingerprint(ds, 10) != fingerprint(Dataset(ds.name, ds.vectors, ds.queries, "dot"), 10)


# --- the Check: brute force finds every true neighbour ------------------------------------


@pytest.mark.parametrize("make", [make_random, make_clustered])
@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_flat_index_recall_is_one(make, metric):
    ds = make(3000, 32, n_queries=40, metric=metric)
    row = evaluate("flat", FlatIndex(ds.dim, metric), ds, batch_repeats=1)
    assert (row["recall@1"], row["recall@10"], row["recall@100"]) == (1.0, 1.0, 1.0)


def test_evaluate_row_has_the_standard_columns():
    ds = make_random(500, 8, n_queries=20)
    index = FlatIndex(8)
    row = evaluate("flat", index, ds, k=5, params={"a": 1, "b": "x"}, batch_repeats=1)
    assert tuple(row) == ROW_FIELDS
    assert (row["n"], row["dim"], row["k"], row["n_queries"]) == (500, 8, 5, 20)
    assert row["params"] == "a=1;b=x"
    assert row["memory_mb"] == index.nbytes / 1e6 > 0
    assert row["build_s"] > 0 and row["mean_ms"] > 0 and row["batch_qps"] > 0
    assert math.isnan(row["speedup"])


def test_measure_reuses_a_built_index_without_rebuilding(monkeypatch):
    """What an nprobe sweep needs: build once with build_index, then measure many times."""
    ds = make_random(500, 8, n_queries=20)
    index = FlatIndex(8)
    build_s = build_index(index, ds)
    assert build_s > 0 and len(index) == ds.n
    assert index.search(ds.vectors[7], 1)[0].tolist() == [7]  # ids = row numbers
    monkeypatch.setattr(index, "build", lambda *args: pytest.fail("measure must not rebuild"))
    row = measure("flat", index, ds, build_s=1.5, k=5, params={"p": 2}, batch_repeats=1)
    assert tuple(row) == ROW_FIELDS
    assert (row["build_s"], row["k"], row["params"], row["recall@10"]) == (1.5, 5, "p=2", 1.0)


def test_add_speedup_divides_by_the_matching_baseline():
    rows = [
        {"index": "flat", "dataset": "a", "metric": "l2", "k": 10, "mean_ms": 4.0},
        {"index": "ivf", "dataset": "a", "metric": "l2", "k": 10, "mean_ms": 0.5},
        {"index": "ivf", "dataset": "b", "metric": "l2", "k": 10, "mean_ms": 0.5},  # no flat
    ]
    speedups = [r["speedup"] for r in add_speedup(rows)]
    assert speedups[:2] == [1.0, 8.0]
    assert math.isnan(speedups[2])


def test_save_csv_round_trip(tmp_path):
    path = tmp_path / "sub" / "out.csv"
    save_csv([{"a": 1, "b": 0.5}, {"a": 2, "b": float("nan")}], path)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"a": "1", "b": "0.5"}, {"a": "2", "b": "nan"}]
