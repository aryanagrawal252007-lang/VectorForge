"""Tests for k-means: the lesson's worked examples, the Check, and the edge cases."""

import numpy as np
import pytest

from vectorforge.datasets import gaussian_mixture, make_clustered
from vectorforge.indexes import kmeans as kmeans_module
from vectorforge.indexes.kmeans import (
    assign,
    greedy_trials,
    kmeans,
    kmeans_plusplus,
    random_init,
    update_centroids,
)

LINE = np.array([[1], [2], [3], [10], [11], [12]], dtype=np.float32)
THREE_GROUPS = np.array([[1], [2], [3], [10], [11], [12], [20], [21], [22]], dtype=np.float32)


def three_blobs(n_per_blob=200, seed=1):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 0], [0, 10]], dtype=np.float32)
    points, labels = gaussian_mixture(3 * n_per_blob, centres, spread=1.0, rng=rng)
    return points, centres, labels


def sq_dist_matrix(A, B):
    """Direct (a - b)^2 sums: no expansion formula, an independent reference."""
    return ((np.asarray(A)[:, None, :] - np.asarray(B)[None, :, :]) ** 2).sum(axis=2)


# --- the worked example from the lesson ---------------------------------------------------


def test_lloyd_steps_of_the_worked_example():
    labels, sq = assign(LINE, [[1], [2]])
    assert labels.tolist() == [0, 1, 1, 1, 1, 1]
    assert sq.sum() == 246

    centroids = update_centroids(LINE, labels, sq, k=2)
    np.testing.assert_allclose(centroids.ravel(), [1, 7.6], rtol=1e-6)
    same_groups = ((LINE[:, 0] - centroids[labels, 0]) ** 2).sum()
    assert same_groups == pytest.approx(89.2, rel=1e-5)  # update alone: 246 -> 89.2

    labels, sq = assign(LINE, centroids)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert sq.sum() == pytest.approx(41.68, rel=1e-5)

    centroids = update_centroids(LINE, labels, sq, k=2)
    assert centroids.ravel().tolist() == [2, 11]
    assert assign(LINE, centroids)[1].sum() == 4


@pytest.mark.parametrize("seed", range(10))
def test_worked_example_converges_from_any_seed(seed):
    result = kmeans(LINE, 2, seed=seed)
    assert sorted(result.centroids.ravel().tolist()) == [2, 11]
    assert result.inertia == 4 and result.converged


# --- the Check: three blobs, and inertia never increases ---------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_finds_the_three_blob_centres(seed):
    points, centres, true_labels = three_blobs()
    result = kmeans(points, 3, seed=seed)
    nearest = sq_dist_matrix(centres, result.centroids).argmin(axis=1)  # true -> found
    assert sorted(nearest.tolist()) == [0, 1, 2]  # one found centroid per blob
    np.testing.assert_allclose(result.centroids[nearest], centres, atol=0.3)
    # every point lands in its own blob's cluster (blobs are 10 standard deviations apart)
    assert np.array_equal(result.labels, nearest[true_labels])


@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("k", [5, 20, 60])
def test_inertia_never_increases(init, k):
    """In exact arithmetic each step can only lower inertia. In float32 the assignment can
    pick the wrong centroid when two are within rounding distance, so allow one part in a
    million; any real bug (a wrong mean, a bad re-seed) is far bigger than that."""
    ds = make_clustered(3000, 16, n_clusters=30, spread=1.0)
    result = kmeans(ds.vectors, k, init=init, tol=0, max_iter=100, seed=k)
    history = np.array(result.inertia_history)
    assert len(history) == result.n_iter + 1
    assert np.all(history[1:] <= history[:-1] * (1 + 1e-6))
    assert result.inertia == pytest.approx(history[-1])


# --- k-means++ seeding ---------------------------------------------------------------------


def test_second_seed_follows_the_d_squared_probabilities():
    """Lesson example: with the first seed at 2, D^2 sends the next seed to the far group
    {20, 21, 22} with probability 1085 / 1332 = 81%, back to {1, 2, 3} with 0.15%."""
    seconds = []
    for seed in range(6000):
        seeds = kmeans_plusplus(THREE_GROUPS, 2, np.random.default_rng(seed))
        if seeds[0, 0] == 2:
            seconds.append(seeds[1, 0])
    seconds = np.array(seconds)
    assert len(seconds) > 400  # the first seed is uniform: about 6000 / 9 runs
    assert np.mean(seconds >= 20) == pytest.approx(1085 / 1332, abs=0.06)
    assert np.mean(seconds <= 3) < 0.01


def test_plusplus_spreads_seeds_better_than_random():
    group = lambda seeds: set((seeds[:, 0] // 10).tolist())  # which of the 3 groups
    runs = range(500)
    pp = np.mean([len(group(kmeans_plusplus(THREE_GROUPS, 3, np.random.default_rng(s)))) == 3
                  for s in runs])
    rnd = np.mean([len(group(random_init(THREE_GROUPS, 3, np.random.default_rng(s)))) == 3
                   for s in runs])
    greedy = np.mean([len(group(kmeans_plusplus(THREE_GROUPS, 3, np.random.default_rng(s),
                                                n_trials=greedy_trials(3)))) == 3 for s in runs])
    assert pp > 0.9  # k-means++ almost always puts one seed in each group
    assert greedy == 1.0  # greedy: always
    assert rnd == pytest.approx(27 / 84, abs=0.07)  # random: 3*3*3 of C(9, 3) = 84 choices


def test_greedy_trials_grow_with_log_k():
    assert [greedy_trials(k) for k in (1, 3, 100, 1024)] == [2, 3, 6, 8]


def test_greedy_seeding_avoids_the_bad_starts_of_plain_seeding():
    """The case that made greedy the default: on three easy blobs, plain k-means++ sometimes
    puts two seeds in one blob; in those runs Lloyd does not pull a centroid across the empty
    space between blobs, so it stops with one centroid between two blobs (inertia ~8x worse)."""
    points, _, _ = three_blobs()
    best = kmeans(points, 3).inertia
    stuck = {init: sum(kmeans(points, 3, init=init, seed=s).inertia > 1.5 * best
                       for s in range(200)) for init in ("greedy-k-means++", "k-means++")}
    assert stuck["greedy-k-means++"] == 0
    assert stuck["k-means++"] > 0  # the weakness is real (3 of 200 when measured)


def test_plusplus_copes_with_fewer_distinct_points_than_k():
    X = np.array([[0, 0]] * 5 + [[1, 1]] * 5, dtype=np.float32)  # 2 distinct points, k = 3
    seeds = kmeans_plusplus(X, 3, np.random.default_rng(0))
    assert np.isfinite(seeds).all()
    result = kmeans(X, 3, seed=0)
    assert np.isfinite(result.centroids).all() and result.inertia == 0


# --- update step and empty clusters ---------------------------------------------------------


def test_update_is_the_mean_of_each_cluster():
    """Repeated labels: `sums[labels] += X` would keep only the last row of each cluster."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 6), dtype=np.float32)
    labels = rng.integers(7, size=500)
    centroids = update_centroids(X, labels, np.zeros(500, dtype=np.float32), k=7)
    for c in range(7):
        np.testing.assert_allclose(centroids[c], X[labels == c].mean(axis=0), rtol=1e-5, atol=1e-6)


def test_empty_cluster_moves_to_the_farthest_point():
    labels, sq = assign(LINE, [[1], [2], [100]])  # nobody is near 100: cluster 2 is empty
    assert 2 not in labels.tolist()
    centroids = update_centroids(LINE, labels, sq, k=3)
    assert centroids[2, 0] == 12  # 12 was the farthest from its centroid (2): 10^2 = 100
    assert np.isfinite(centroids).all()
    assert assign(LINE, centroids)[1].sum() <= sq.sum()  # still no increase


# --- assignment ---------------------------------------------------------------------------


def test_assign_matches_direct_distances_in_any_chunk_size(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 16), dtype=np.float32)
    C = rng.standard_normal((37, 16), dtype=np.float32)
    want = sq_dist_matrix(X, C)
    whole = assign(X, C)
    monkeypatch.setattr(kmeans_module, "_CHUNK_BYTES", 4 * 37 * 7)  # 7 rows per chunk
    chunked = assign(X, C)
    for labels, sq in (whole, chunked):
        assert np.array_equal(labels, want.argmin(axis=1))
        np.testing.assert_allclose(sq, want.min(axis=1), rtol=1e-4, atol=1e-4)


# --- the whole algorithm ------------------------------------------------------------------


def test_one_cluster_is_the_mean_and_n_clusters_cost_nothing():
    points, _, _ = three_blobs(n_per_blob=20)
    one = kmeans(points, 1)
    np.testing.assert_allclose(one.centroids[0], points.mean(axis=0), rtol=1e-5, atol=1e-5)
    # Each point is its own cluster. Not exactly 0: ||x||^2 - 2 x.x + ||x||^2 leaves float32
    # rounding noise (~1e-6 per point, step 5), so compare with the data's own scale.
    assert kmeans(points, len(points)).inertia < 1e-6 * one.inertia


def test_same_seed_same_result():
    ds = make_clustered(2000, 8, n_clusters=10)
    a, b = kmeans(ds.vectors, 10, seed=3), kmeans(ds.vectors, 10, seed=3)
    assert np.array_equal(a.centroids, b.centroids) and np.array_equal(a.labels, b.labels)
    assert a.inertia_history == b.inertia_history


def test_training_on_a_sample_still_labels_every_point():
    points, centres, _ = three_blobs(n_per_blob=2000)
    result = kmeans(points, 3, sample_size=300, seed=0)
    assert result.labels.shape == (6000,) and result.labels.dtype == np.int64
    assert result.inertia == pytest.approx(assign(points, result.centroids)[1].sum(), rel=1e-6)
    nearest = sq_dist_matrix(centres, result.centroids).argmin(axis=1)
    np.testing.assert_allclose(result.centroids[nearest], centres, atol=0.3)


def test_sample_at_least_n_means_no_sampling():
    points, _, _ = three_blobs(n_per_blob=50)
    a, b = kmeans(points, 3, seed=0), kmeans(points, 3, sample_size=10_000, seed=0)
    assert np.array_equal(a.centroids, b.centroids)


def test_max_iter_is_respected():
    ds = make_clustered(3000, 16, n_clusters=30, spread=1.0)
    result = kmeans(ds.vectors, 30, init="random", max_iter=1, tol=0)
    assert result.n_iter == 1 and len(result.inertia_history) == 2
    assert result.centroids.dtype == np.float32


@pytest.mark.parametrize(
    ("X", "k", "kwargs"),
    [
        (LINE, 0, {}),
        (LINE, 7, {}),
        (LINE, True, {}),
        (LINE, 2.5, {}),
        (LINE, 2, {"init": "bogus"}),
        (LINE, 2, {"max_iter": 0}),
        (LINE, 2, {"tol": -1.0}),
        (LINE, 3, {"sample_size": 2}),
        (np.arange(6.0), 2, {}),
        (np.empty((0, 2)), 1, {}),
        (np.array([[1.0], [np.nan]]), 1, {}),
    ],
    ids=["k=0", "k>N", "k=True", "k=2.5", "bad-init", "max_iter=0", "negative-tol",
         "sample<k", "1-D", "empty", "nan"],
)
def test_bad_input_is_rejected(X, k, kwargs):
    with pytest.raises(ValueError):
        kmeans(X, k, **kwargs)


def test_converged_result_is_a_fixed_point_of_lloyd():
    """Converged means one more round changes nothing: assigning the points to the final
    centroids gives the same labels, and their means are the same centroids."""
    ds = make_clustered(3000, 16, n_clusters=30, spread=1.0)
    result = kmeans(ds.vectors, 30, init="random", tol=0, max_iter=100, seed=1)
    assert result.converged and result.n_iter > 1  # this start needs several rounds
    labels, sq = assign(ds.vectors, result.centroids)
    assert np.array_equal(labels, result.labels)
    np.testing.assert_array_equal(update_centroids(ds.vectors, labels, sq, 30), result.centroids)
