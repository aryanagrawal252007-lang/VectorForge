"""Tests for the seeded synthetic datasets."""

import numpy as np
import pytest

from vectorforge.datasets import Dataset, gaussian_mixture, make_clustered, make_random

MAKERS = [make_random, make_clustered]


@pytest.mark.parametrize("make", MAKERS)
def test_shapes_dtype_and_name(make):
    ds = make(500, 16, n_queries=7, metric="cosine")
    assert (ds.n, ds.dim, ds.n_queries, ds.metric) == (500, 16, 7, "cosine")
    assert ds.vectors.dtype == ds.queries.dtype == np.float32
    assert "n500-d16" in ds.name


@pytest.mark.parametrize("make", MAKERS)
def test_same_seed_same_data_other_seed_other_data(make):
    a, b, c = make(300, 8, seed=1), make(300, 8, seed=1), make(300, 8, seed=2)
    assert np.array_equal(a.vectors, b.vectors) and np.array_equal(a.queries, b.queries)
    assert not np.array_equal(a.vectors, c.vectors)
    assert a.name == b.name != c.name


@pytest.mark.parametrize("make", MAKERS)
def test_data_is_read_only(make):
    ds = make(10, 4, n_queries=2)
    with pytest.raises(ValueError, match="read-only"):
        ds.vectors[0, 0] = 1.0
    with pytest.raises(AttributeError):  # frozen dataclass: fields cannot be replaced
        ds.vectors = np.zeros((10, 4))


@pytest.mark.parametrize("make", MAKERS)
def test_queries_are_not_copies_of_stored_vectors(make):
    ds = make(2000, 8, n_queries=50)
    d = ((ds.queries[:, None, :] - ds.vectors[None, :, :]) ** 2).sum(axis=2)
    assert d.min() > 0


def test_mixture_points_are_nearest_to_their_own_centre():
    rng = np.random.default_rng(0)
    centres = rng.standard_normal((10, 64), dtype=np.float32)
    points, labels = gaussian_mixture(1000, centres, spread=0.5, rng=rng)
    to_centres = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    assert np.array_equal(to_centres.argmin(axis=1), labels)
    assert set(labels.tolist()) == set(range(10))  # every cluster is used


def test_zero_spread_puts_points_on_the_centres():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 10]], dtype=np.float32)
    points, labels = gaussian_mixture(20, centres, spread=0.0, rng=rng)
    assert np.array_equal(points, centres[labels])


def test_clustered_data_has_closer_nearest_neighbours_than_random():
    """The structure approximate indexes exploit: nearest neighbour much closer than typical."""

    def contrast(ds):
        d = np.sqrt(((ds.queries[:, None, :] - ds.vectors[None, :, :]) ** 2).sum(axis=2))
        return np.median(np.median(d, axis=1) / d.min(axis=1))

    assert contrast(make_clustered(2000, 64, n_clusters=20, n_queries=50)) > 1.8
    assert contrast(make_random(2000, 64, n_queries=50)) < 1.4


def test_dataset_copies_and_converts_its_input():
    vectors = np.arange(6).reshape(3, 2)  # integers
    ds = Dataset("tiny", vectors, [[0, 1]])
    assert ds.vectors.dtype == np.float32
    vectors[0, 0] = 99  # the caller's array stays theirs (and writable)
    assert ds.vectors[0, 0] == 0


@pytest.mark.parametrize(
    ("vectors", "queries", "metric", "message"),
    [
        ([1.0, 2.0], [[1.0, 2.0]], "l2", "2-D"),
        ([[1.0, 2.0]], [[1.0, 2.0, 3.0]], "l2", "differ in dimension"),
        ([[1.0, 2.0]], [[1.0, 2.0]], "manhattan", "unknown metric"),
    ],
    ids=["1-d-vectors", "dim-mismatch", "bad-metric"],
)
def test_bad_dataset_is_rejected(vectors, queries, metric, message):
    with pytest.raises(ValueError, match=message):
        Dataset("bad", vectors, queries, metric)


@pytest.mark.parametrize(
    "kwargs",
    [{"n": 0}, {"dim": 0}, {"n_queries": -1}, {"n_clusters": 0}, {"spread": -1.0}],
    ids=["n", "dim", "queries", "clusters", "spread"],
)
def test_bad_sizes_are_rejected(kwargs):
    args = {"n": 10, "dim": 4} | kwargs
    with pytest.raises(ValueError):
        make_clustered(**args)
