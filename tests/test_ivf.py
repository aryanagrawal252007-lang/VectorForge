"""Tests for IVFIndex, checked against FlatIndex (brute force) and hand-solved examples."""

import numpy as np
import pytest

from vectorforge.datasets import make_clustered, make_random
from vectorforge.evaluation import ground_truth
from vectorforge.indexes import ivf as ivf_module
from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.metrics import distance, squared_norms

METRICS = ["l2", "cosine", "dot"]
MAKERS = [make_random, make_clustered]

# The lesson's 2-D example: two "plus" shapes whose means are exactly A = (0, 0) and
# B = (4, 0), so the cell border is the line x = 2. B's left arm is stretched to (2.5, 0)
# (and its right arm to (5.5, 0), keeping the mean at 4): a point just across the border.
BORDER_X = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1],  # ids 0-4: A's plus
            [4, 0], [2.5, 0], [5.5, 0], [4, 1], [4, -1]]  # ids 5-9: B's plus  # fmt: skip
BORDER_Q = [1.9, 0]  # 1.9 from A, 2.1 from B: probes A first


def border_index():
    index = IVFIndex(2, nlist=2)
    index.build(np.arange(10), BORDER_X)
    return index


def built(ds, **kwargs):
    index = IVFIndex(ds.dim, ds.metric, **kwargs)
    index.build(np.arange(ds.n), ds.vectors)
    return index


def flat_for(ds):
    index = FlatIndex(ds.dim, ds.metric)
    index.build(np.arange(ds.n), ds.vectors)
    return index


# --- the lesson example: a neighbour just across the border --------------------------


def test_border_example_cells():
    index = border_index()
    a, b = (0, 1) if index.centroids[0, 0] < 2 else (1, 0)  # which cell is A's
    assert index.centroids[a] == pytest.approx([0, 0])
    assert index.centroids[b] == pytest.approx([4, 0])
    assert sorted(index.cell_ids(a).tolist()) == [0, 1, 2, 3, 4]
    assert sorted(index.cell_ids(b).tolist()) == [5, 6, 7, 8, 9]  # (2.5, 0) is in B's cell
    assert index.probe([BORDER_Q], nprobe=2).tolist() == [[a, b]]  # A nearer: probed first


def test_border_example_nprobe_1_misses_the_true_neighbour_and_2_finds_it():
    index = border_index()
    ids, dists = index.search(BORDER_Q, 1, nprobe=1)
    assert (ids.tolist(), dists.tolist()) == ([1], [pytest.approx(0.81)])  # (1, 0), 0.9 away
    ids, dists = index.search(BORDER_Q, 1, nprobe=2)
    assert (ids.tolist(), dists.tolist()) == ([6], [pytest.approx(0.36)])  # (2.5, 0), 0.6 away


def test_a_small_cell_is_padded():
    ids, dists = border_index().search(BORDER_Q, 8, nprobe=1)  # A's cell holds only 5
    assert sorted(ids[:5].tolist()) == [0, 1, 2, 3, 4]
    assert ids[5:].tolist() == [MISSING_ID] * 3
    assert np.isinf(dists[5:]).all() and np.isfinite(dists[:5]).all()


# --- PLAN check: nprobe = nlist is brute force -----------------------------------------


@pytest.mark.parametrize("make", MAKERS)
@pytest.mark.parametrize("metric", METRICS)
def test_nprobe_equal_to_nlist_gives_flat_results(make, metric):
    """Ids exactly, ties included (candidate rows are scanned in ascending order).
    Distances to float32 rounding: BLAS may sum a 1-query and a 30-query multiply in a
    different order."""
    ds = make(2000, 16, n_queries=30, metric=metric)
    index = built(ds)
    ids, dists = index.search_batch(ds.queries, 10, nprobe=index.nlist)
    flat_ids, flat_dists = flat_for(ds).search_batch(ds.queries, 10)
    assert np.array_equal(ids, flat_ids)
    assert np.allclose(dists, flat_dists, rtol=1e-5, atol=1e-5)


def test_a_tie_across_cells_goes_to_the_lower_id_as_in_flat():
    """Cells L (centroid (-2, 0), rows 0-3) and R (centroid (2, 0), rows 4-8). The query
    (0.5, 0) is nearer R, so R is probed first; a = (-1, 0) (row 0, in L) and b = (2, 0)
    (row 4, in R) are both 1.5 from it. Without sorting the candidate rows, R's rows would
    come first and b would win the tie; FlatIndex gives a first."""
    X = [[-1, 0], [-3, 0], [-2, 1], [-2, -1], [2, 0], [2, 1], [2, -1], [1, 0], [3, 0]]
    index = IVFIndex(2, nlist=2)
    index.build(np.arange(9), X)
    assert index.cell_ids(index.probe([[0.5, 0]], 1)[0, 0]).tolist() == [4, 5, 6, 7, 8]
    ids, dists = index.search([0.5, 0], 3, nprobe=2)
    assert (ids.tolist(), dists.tolist()) == ([7, 0, 4], [0.25, 2.25, 2.25])


@pytest.mark.parametrize("metric", METRICS)
def test_recall_never_drops_as_nprobe_grows(metric):
    """Probed cells are nested (the best p cells are inside the best p + 1), and the scan
    is exact, so a true neighbour found with p cells is still found with p + 1."""
    ds = make_clustered(2000, 16, n_clusters=10, n_queries=30, metric=metric)
    index = built(ds)
    true, _ = ground_truth(ds, 10)
    hits_before = np.zeros(ds.n_queries)
    for nprobe in range(1, index.nlist + 1):
        found, _ = index.search_batch(ds.queries, 10, nprobe=nprobe)
        hits = (true[:, :, None] == found[:, None, :]).any(axis=2).sum(axis=1)
        assert (hits >= hits_before).all(), f"a query lost a neighbour at nprobe={nprobe}"
        hits_before = hits
    assert (hits_before == 10).all()


def test_clustered_data_needs_few_probes():
    """The lesson's prediction, at small scale: neighbours sit in their cluster's cells."""
    ds = make_clustered(4000, 32, n_clusters=10, n_queries=50)
    index = built(ds)  # nlist 63: ~6 cells per cluster
    true, _ = ground_truth(ds, 10)
    found, _ = index.search_batch(ds.queries, 10, nprobe=8)  # 13% of the cells
    hits = (true[:, :, None] == found[:, None, :]).any(axis=2).mean()
    assert hits >= 0.95


# --- cells -----------------------------------------------------------------------------


@pytest.mark.parametrize("make", MAKERS)
@pytest.mark.parametrize("metric", METRICS)
def test_every_vector_is_in_exactly_one_cell_its_nearest_centroid(make, metric):
    ds = make(1500, 8, n_queries=1, metric=metric)
    index = built(ds)
    cells = [index.cell_ids(c) for c in range(index.nlist)]
    assert sorted(np.concatenate(cells).tolist()) == list(range(ds.n))  # each id once
    assert all((np.diff(c) > 0).all() for c in cells)  # ascending inside a cell (stable sort)
    assert index.cell_sizes.tolist() == [len(c) for c in cells]
    d = distance(ds.vectors, index.centroids, metric)  # independent of the index's code
    for c, ids in enumerate(cells):
        assert (d[ids, c] <= d[ids].min(axis=1) + 1e-4).all()  # up to float32 rounding


def test_cosine_centroids_are_unit_length():
    ds = make_random(500, 8, n_queries=1, metric="cosine")
    assert np.allclose(squared_norms(built(ds).centroids), 1, atol=1e-5)


@pytest.mark.parametrize("metric", METRICS)
def test_probe_ranks_cells_by_centroid_distance(metric):
    ds = make_random(800, 8, n_queries=5, metric=metric)
    index = built(ds)
    order = np.argsort(distance(ds.queries, index.centroids, metric), axis=1, kind="stable")
    assert np.array_equal(index.probe(ds.queries, index.nlist), order)
    assert np.array_equal(index.probe(ds.queries, 3), order[:, :3])


def test_default_nlist_is_sqrt_n_and_k_means_trains_on_256_points_per_cell(monkeypatch):
    sample_sizes = []
    real_kmeans = ivf_module.kmeans

    def spy(X, k, **kwargs):  # records what IVF asks k-means for, then runs it
        sample_sizes.append(kwargs["sample_size"])
        return real_kmeans(X, k, **kwargs)

    monkeypatch.setattr(ivf_module, "kmeans", spy)
    ds = make_random(1000, 4, n_queries=1)
    assert built(ds).nlist == 32  # round(sqrt(1000)) = round(31.6)
    assert built(ds, nlist=2).nlist == 2
    assert sample_sizes == [1000, 512]  # min(N, 256 x nlist)
    built(ds, nlist=2, train_size=100)
    assert sample_sizes[-1] == 100


# --- adding, building, state -------------------------------------------------------------


def test_add_after_build_goes_into_the_nearest_cells_and_is_searchable():
    ds = make_clustered(2000, 8, n_clusters=5, n_queries=20)
    index = IVFIndex(8, nlist=20)
    index.build(np.arange(1500), ds.vectors[:1500])
    centroids = index.centroids.copy()
    index.add(np.arange(1500, 2000), ds.vectors[1500:])
    assert len(index) == 2000 and index.cell_sizes.sum() == 2000
    assert np.array_equal(index.centroids, centroids)  # no retraining
    new_cell = distance(ds.vectors[1500:], centroids, "l2").argmin(axis=1)
    for c in range(index.nlist):
        ids = index.cell_ids(c)
        assert sorted(ids[ids >= 1500].tolist()) == (np.flatnonzero(new_cell == c) + 1500).tolist()
    ids, _ = index.search_batch(ds.queries, 10, nprobe=index.nlist)
    assert np.array_equal(ids, flat_for(ds).search_batch(ds.queries, 10)[0])


def test_before_build_there_are_no_cells():
    index = IVFIndex(4, nlist=3)
    assert not index.is_trained and index.nlist == 3 and len(index) == 0
    assert IVFIndex(4).nlist is None  # decided at build time
    with pytest.raises(RuntimeError, match="build"):
        index.add([0], [[1, 2, 3, 4]])
    for needs_cells in (
        lambda: index.centroids,
        lambda: index.cell_sizes,
        lambda: index.probe([[0, 0, 0, 0]]),
    ):
        with pytest.raises(RuntimeError, match="build"):
            needs_cells()
    ids, dists = index.search([1, 2, 3, 4], 2)  # empty index: padding only
    assert ids.tolist() == [MISSING_ID] * 2 and np.isinf(dists).all()


def test_build_is_atomic_and_replaces_the_contents():
    index = border_index()
    before = index.search(BORDER_Q, 3, nprobe=2)
    bad = np.array(BORDER_X, dtype=np.float32)
    bad[4, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        index.build(np.arange(10), bad)
    assert len(index) == 10
    assert np.array_equal(index.search(BORDER_Q, 3, nprobe=2)[0], before[0])
    index.build([7, 8], [[0, 0], [9, 9]])
    assert len(index) == 2 and index.nlist == 2
    assert index.search(BORDER_Q, 3, nprobe=2)[0].tolist() == [7, 8, MISSING_ID]


def test_same_seed_same_index():
    ds = make_random(1000, 8, n_queries=10)
    a, b, c = built(ds, seed=1), built(ds, seed=1), built(ds, seed=2)
    assert np.array_equal(a.centroids, b.centroids)
    assert all(np.array_equal(a.cell_ids(i), b.cell_ids(i)) for i in range(a.nlist))
    assert not np.array_equal(a.centroids, c.centroids)


def test_nbytes_is_the_store_plus_lists_and_centroids():
    ds = make_random(1000, 8, n_queries=1)
    index = built(ds, nlist=10)
    store_only = FlatIndex(8)
    store_only.build(np.arange(1000), ds.vectors)
    # 16 B per vector (cell label + sorted row), 11 offsets, 10 centroids of 8 + their norms
    assert index.nbytes == store_only.nbytes + 16 * 1000 + 8 * 11 + 10 * 8 * 4 + 10 * 4


# --- search API ----------------------------------------------------------------------------


def test_nprobe_property_and_per_call_override():
    ds = make_random(1000, 8, n_queries=10)
    index = built(ds, nprobe=1)
    one = index.search_batch(ds.queries, 5)[0]
    assert np.array_equal(one, index.search_batch(ds.queries, 5, nprobe=1)[0])
    index.nprobe = index.nlist
    assert index.nprobe == index.nlist
    flat_ids, _ = flat_for(ds).search_batch(ds.queries, 5)
    assert np.array_equal(index.search_batch(ds.queries, 5)[0], flat_ids)
    assert np.array_equal(index.search_batch(ds.queries, 5, nprobe=1)[0], one)  # call wins
    capped = index.search_batch(ds.queries, 5, nprobe=10 * index.nlist)[0]  # capped at nlist
    assert np.array_equal(capped, index.search_batch(ds.queries, 5)[0])


@pytest.mark.parametrize("metric", METRICS)
def test_batch_equals_single_searches(metric):
    ds = make_random(1000, 8, n_queries=12, metric=metric)
    index = built(ds, nprobe=3)
    batch_ids, batch_dists = index.search_batch(ds.queries, 5)
    for q, ids, dists in zip(ds.queries, batch_ids, batch_dists, strict=True):
        single_ids, single_dists = index.search(q, 5)
        assert np.array_equal(single_ids, ids)
        assert np.allclose(single_dists, dists, rtol=1e-5, atol=1e-5)


def test_zero_queries_and_k_zero_keep_their_shapes():
    index = border_index()
    ids, dists = index.search_batch(np.empty((0, 2)), 4)
    assert ids.shape == dists.shape == (0, 4)
    ids, dists = index.search(BORDER_Q, 0)
    assert ids.shape == dists.shape == (0,)


@pytest.mark.parametrize(
    "kwargs", [{"nlist": 0}, {"nprobe": 0}, {"nprobe": True}, {"nlist": 2.5}, {"train_size": 0}]
)
def test_bad_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        IVFIndex(2, **kwargs)


def test_bad_build_and_search_input():
    with pytest.raises(ValueError, match="at least one"):
        IVFIndex(2).build([], np.empty((0, 2)))
    with pytest.raises(ValueError, match="at least 20 vectors"):
        IVFIndex(2, nlist=20).build(np.arange(10), BORDER_X)
    with pytest.raises(ValueError, match="train_size"):
        IVFIndex(2, nlist=4, train_size=3).build(np.arange(10), BORDER_X)
    index = border_index()
    with pytest.raises(ValueError, match="shape"):
        index.search_batch([[1, 2, 3]], 1)
    with pytest.raises(ValueError, match="use search_batch"):
        index.search([[1, 2]], 1)
    with pytest.raises(ValueError, match="k"):
        index.search(BORDER_Q, -1)
    with pytest.raises(ValueError, match="nprobe"):
        index.search(BORDER_Q, 1, nprobe=0)
    with pytest.raises(ValueError, match="nprobe"):
        index.nprobe = -3
    with pytest.raises(IndexError):
        index.cell_ids(2)


def test_is_an_index_and_later_features_say_when():
    index = border_index()
    assert isinstance(index, Index)
    assert (index.dim, index.metric) == (2, "l2")
    with pytest.raises(NotImplementedError, match="step 21"):
        index.delete([1])
    with pytest.raises(NotImplementedError, match="step 20"):
        index.save("x")
    with pytest.raises(NotImplementedError, match="step 20"):
        IVFIndex.load("x")
