"""Tests for IVFPQIndex, IVFIndex with int8 storage, and the store that keeps no vectors.

test_persistence.py, test_threads.py, test_delete.py and test_filter.py run their tests on them too.
"""

import numpy as np
import pytest

from vectorforge.datasets import make_clustered
from vectorforge.engine import VectorForge
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.ivf_pq import RERANK, IVFPQIndex
from vectorforge.metrics import distance, normalize
from vectorforge.persistence import IndexFileError
from vectorforge.quantize import PQSettings, ProductQuantizer
from vectorforge.store import VectorStore

METRICS = ["l2", "cosine", "dot"]
STORAGES = ["int8", "float32", "none"]
N, DIM, M, CELLS = 2_500, 24, 6, 20
DATA = make_clustered(N, DIM, n_queries=60, seed=4)
X, QUERIES = DATA.vectors, DATA.queries


def built(metric="l2", n=N, m=M, nlist=CELLS, nprobe=CELLS, **settings):
    index = IVFPQIndex(DIM, metric, nlist, nprobe, m, **settings)
    index.build(np.arange(n), X[:n])
    return index


def rounded(index):
    """x' = c + r' of every row: what its code stands for. Dead rows have no code: NaN."""
    vectors, order = np.full((index._store.n_rows, DIM), np.nan, np.float32), index._lists.order
    residuals = index._quantizer.decode(index._codes)  # the codes are in the order of the lists
    vectors[order] = index.centroids[index._labels[order]] + residuals
    return vectors


def recall(found, true):
    return np.mean([np.isin(t, f).mean() for t, f in zip(true, found, strict=True)])


def assert_searches_the_codes(index, rows, **options):
    """Without re-ranking: the same as brute force over the vectors x' in these rows."""
    ids, dists = index.search_batch(QUERIES, 10, rerank=0, **options)
    every = distance(QUERIES, rounded(index)[rows], index.metric)
    np.testing.assert_allclose(dists, np.sort(every, axis=1)[:, :10], rtol=1e-4, atol=1e-4)
    row_of = {vector_id: i for i, vector_id in enumerate(index._store.row_to_id[rows].tolist())}
    found = np.array([[row_of[i] for i in line] for line in ids.tolist()])
    of_ids = np.take_along_axis(every, found, axis=1)
    np.testing.assert_allclose(of_ids, dists, rtol=1e-4, atol=1e-4)


# --- the three stages --------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_with_all_cells_and_all_vectors_reranked_it_is_brute_force(metric):
    index, flat = built(metric, rerank=N, storage="float32"), FlatIndex(DIM, metric)
    flat.build(np.arange(N), X)
    (ids, dists), (true_ids, true_dists) = (i.search_batch(QUERIES, 10) for i in (index, flat))
    np.testing.assert_array_equal(ids, true_ids)
    np.testing.assert_allclose(dists, true_dists, rtol=1e-4, atol=1e-5)


def test_the_example_from_the_lesson():
    """c = (10, 10), r' = (0.5, -0.25), q = (11, 10): 221 - 2 x 210 - 2 x 3 + 205.3125 = 0.3125."""
    index = IVFPQIndex(2, nlist=1, nprobe=1, m=1, storage="none")
    index.build([1, 2], [[10.5, 9.75], [9.5, 10.25]])
    assert index.centroids.tolist() == [[10, 10]]
    assert index._code_sq_norms[0] == 205.3125
    ids, dists = index.search([11, 10], 1)
    assert ids.tolist() == [1] and dists.tolist() == [0.3125]


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("metric", METRICS)
def test_one_table_for_all_cells_gives_the_distance_to_what_the_codes_stand_for(metric, storage):
    index = built(metric, 2_000, storage=storage)
    assert_searches_the_codes(index, np.arange(2_000))
    index.add(np.arange(2_000, N), X[2_000:])
    assert_searches_the_codes(index, np.arange(N))
    index.delete(np.arange(300, 700), auto_compact=False)
    left = np.setdiff1d(np.arange(N), np.arange(300, 700))
    assert_searches_the_codes(index, left)
    index.add(np.arange(300, 310), X[300:310])  # in new rows, at the end
    assert_searches_the_codes(index, np.append(left, np.arange(N, N + 10)))
    index.delete(np.arange(300, 310), auto_compact=False)
    index.compact()
    assert len(index._codes) == len(index._code_sq_norms) == len(left)
    assert_searches_the_codes(index, np.arange(len(left)))


def test_only_the_probed_cells_are_scanned():
    index = built(rerank=N, storage="float32")
    for query, cells in zip(QUERIES[:10], index.probe(QUERIES[:10], 2), strict=True):
        inside = np.concatenate([index.cell_ids(c) for c in cells])
        ids, _ = index.search(query, len(inside) + 5, nprobe=2)
        assert sorted(ids[: len(inside)].tolist()) == sorted(inside.tolist())
        assert ids[len(inside) :].tolist() == [-1] * 5


def test_residuals_are_rounded_with_a_smaller_error_than_whole_vectors():
    """With as many cells as clusters. With fewer, residuals still hold the distances between the
    clusters of a cell, and less is gained."""
    index = built(nlist=100, storage="none")
    whole = ProductQuantizer.train(X, PQSettings(M))
    error = ((rounded(index) - X) ** 2).sum(axis=1).mean()
    assert error < 0.6 * ((whole.decode(whole.encode(X)) - X) ** 2).sum(axis=1).mean()


def test_the_codes_are_trained_on_a_sample_of_the_residuals():
    index = built(pq_train_size=300, seed=7)
    rows = np.sort(np.random.default_rng(7).choice(N, size=300, replace=False))
    residuals = (X - index.centroids[index._labels])[rows]
    expected = ProductQuantizer.train(residuals, PQSettings(M, 300, 7))
    np.testing.assert_array_equal(index._quantizer.codebooks, expected.codebooks)
    np.testing.assert_array_equal(built(pq_train_size=300, seed=7)._codes, index._codes)


# --- re-ranking --------------------------------------------------------------------------------


@pytest.mark.parametrize("storage", ["int8", "float32"])
@pytest.mark.parametrize("metric", METRICS)
def test_reranking_returns_distances_to_the_vectors_in_the_store(metric, storage):
    index = built(metric, storage=storage, rerank=40)
    ids, dists = index.search_batch(QUERIES, 10)
    kept = index._store.vectors
    for query, one_ids, one_dists in zip(QUERIES, ids, dists, strict=True):
        exact = distance(query, kept[one_ids], metric)
        np.testing.assert_allclose(one_dists, exact, rtol=1e-4, atol=1e-4)
    assert (np.diff(dists, axis=1) >= 0).all()


def test_the_more_candidates_the_better():
    index = built(m=2, storage="float32")  # coarse codes, which need many candidates
    true = FlatIndex(DIM)
    true.build(np.arange(N), X)
    true_ids = true.search_batch(QUERIES, 10)[0]
    found = {r: index.search_batch(QUERIES, 10, rerank=r)[0] for r in (0, 10, 30, 100, N)}
    recalls = [recall(ids, true_ids) for ids in found.values()]
    assert recalls[1:] == sorted(recalls[1:]) and recalls[1] < recalls[2] < recalls[-1] == 1
    # As many candidates as results: equally good ones by their codes, in another order. Vectors with
    # the same code are tied, and then any of them can be in the 10th place.
    by_code = [np.sort(np.take_along_axis(distance(QUERIES, rounded(index), "l2"), found[r], axis=1))
               for r in (0, 10)]  # fmt: skip
    np.testing.assert_allclose(*by_code, rtol=1e-4)
    assert (found[0] != found[10]).any() and abs(recalls[0] - recalls[1]) < 0.05


def test_ties_after_reranking_go_to_the_lower_row_as_in_brute_force():
    """Every vector is there four times. Whole numbers, so that equal distances are exactly equal."""
    vectors, queries = np.tile(np.rint(X[:400]), (4, 1)), np.rint(QUERIES)
    index, flat = IVFPQIndex(DIM, nlist=30, nprobe=5, m=M, storage="float32"), FlatIndex(DIM)
    for each in (index, flat):
        each.build(np.arange(1_600), vectors)
    for query in queries:
        inside = np.concatenate([index.cell_ids(c) for c in index.probe(query[None])[0]])
        ids, dists = index.search(query, 10, rerank=1_600)
        true_ids, true_dists = flat.search(query, 10, allowed=flat.allow(inside))
        assert ids.tolist() == true_ids.tolist() and dists.tolist() == true_dists.tolist()


def test_rerank_below_k_counts_as_k():
    index = built(storage="float32")
    for few, enough in zip(
        index.search_batch(QUERIES, 10, rerank=1),
        index.search_batch(QUERIES, 10, rerank=10),
        strict=True,
    ):
        np.testing.assert_array_equal(few, enough)


def test_rerank_can_be_set_for_the_index_or_for_one_search():
    index = built()
    assert index.rerank == RERANK and index.storage == "int8" and index.m == M
    index.rerank = 15
    for a, b in zip(index.search_batch(QUERIES, 5), built().search_batch(QUERIES, 5, rerank=15),
                    strict=True):  # fmt: skip
        np.testing.assert_array_equal(a, b)
    one = index.search(QUERIES[0], 5, rerank=0)[1]
    np.testing.assert_allclose(one, index.search_batch(QUERIES, 5, rerank=0)[1][0], rtol=1e-5)
    for bad in (-1, 1.5, True, "10"):
        with pytest.raises(ValueError, match="rerank must be an integer >= 0"):
            index.rerank = bad
        with pytest.raises(ValueError, match="rerank must be an integer >= 0"):
            index.search(QUERIES[0], 5, rerank=bad)
    assert index.rerank == 15


# --- without vectors ----------------------------------------------------------------------------


def test_reranking_without_vectors_is_an_error_everywhere():
    with pytest.raises(ValueError, match="rerank = 100 needs vectors, but storage 'none'"):
        IVFPQIndex(DIM, m=M, storage="none", rerank=100)
    index = built(storage="none")
    assert index.rerank == 0  # what the default means here
    before = index.search_batch(QUERIES, 10)
    with pytest.raises(ValueError, match="use rerank=0, or build the index with storage 'int8'"):
        index.rerank = 1
    with pytest.raises(ValueError, match="storage 'none' keeps none"):
        index.search(QUERIES[0], 10, rerank=500)
    with pytest.raises(ValueError, match="storage 'none' keeps none"):
        index.search_batch(QUERIES, 10, rerank=500)
    index.rerank = 0
    explicit = built(storage="none", rerank=0).search_batch(QUERIES, 10, rerank=0)
    for a, b, c in zip(before, index.search_batch(QUERIES, 10), explicit, strict=True):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)


def test_without_vectors_there_are_none(tmp_path):
    index = built(storage="none")
    assert index._store.data.shape == (N, 0) and index._store.data.nbytes == 0
    with pytest.raises(RuntimeError, match="vectors were not kept"):
        index._store.get(3)
    index.save(tmp_path / "idx")
    assert not {"vectors.npy", "codes.npy"} & {file.name for file in (tmp_path / "idx").iterdir()}
    assert IVFPQIndex.load(tmp_path / "idx").rerank == 0


def test_the_other_indexes_need_vectors():
    for make in (FlatIndex, IVFIndex, HNSWIndex):
        with pytest.raises(ValueError, match="only IVFPQIndex can search without them"):
            make(DIM, storage="none")


@pytest.mark.parametrize("metric", METRICS)
def test_few_vectors_pass_a_filter(metric):
    """Fewer than a search scans anyway: all of them are scored, whatever cells they are in. The
    distances are the same as in a search without the filter: of the codes, or of the vectors."""
    rows = np.arange(7, N, 97)
    index = built(metric, nprobe=2, storage="none")
    assert_searches_the_codes(index, rows, allowed=index.allow(rows))
    index = built(metric, nprobe=2, storage="float32")
    assert_searches_the_codes(index, rows, allowed=index.allow(rows))
    exact = FlatIndex(DIM, metric)
    exact.build(rows, X[rows])
    ids, dists = index.search_batch(QUERIES, 10, rerank=10, allowed=index.allow(rows))
    np.testing.assert_array_equal(ids, exact.search_batch(QUERIES, 10)[0])
    np.testing.assert_allclose(dists, exact.search_batch(QUERIES, 10)[1], rtol=1e-4, atol=1e-4)


# --- memory --------------------------------------------------------------------------------------


def test_bytes_per_vector():
    """The codes come on top: with int8 vectors it needs more than IVF with int8 vectors."""
    ivf = {s: IVFIndex(DIM, nlist=CELLS, storage=s) for s in ("int8", "float32")}
    for index in ivf.values():
        index.build(np.arange(N), X)
    books = 256 * DIM * 4
    for storage, plain in ivf.items():
        assert built(storage=storage).nbytes == plain.nbytes + N * (M + 4) + books
    levels = 8 * DIM
    assert built(storage="none").nbytes == ivf["int8"].nbytes - N * DIM - levels + N * (M + 4) + books


def test_mapped_only_the_vectors_stay_on_the_disk(tmp_path):
    index = built(storage="float32")
    index.save(tmp_path / "idx")
    loaded = IVFPQIndex.load(tmp_path / "idx", mmap=True)

    def on_disk(array):
        while isinstance(array, np.ndarray):
            if isinstance(array, np.memmap):
                return True
            array = array.base
        return False

    assert on_disk(loaded._store._data)
    assert not on_disk(loaded._codes) and not on_disk(loaded._code_sq_norms)
    for a, b in zip(index.search_batch(QUERIES, 10), loaded.search_batch(QUERIES, 10), strict=True):
        np.testing.assert_array_equal(a, b)


# --- building, adding, files -----------------------------------------------------------------------


def test_fewer_vectors_than_centroids():
    """Then every residual is a centroid, and nothing is rounded."""
    index = built(n=40, nlist=4, storage="none")
    assert index._quantizer.k == 40
    np.testing.assert_allclose(rounded(index), X[:40], atol=1e-5)
    index.add(np.arange(40, 90), X[40:90])
    assert_searches_the_codes(index, np.arange(90), nprobe=4)


def test_for_cosine_the_lengths_of_the_vectors_change_nothing():
    lengths = np.random.default_rng(0).uniform(0.1, 50, size=(N, 1)).astype(np.float32)
    index = IVFPQIndex(DIM, "cosine", CELLS, CELLS, M)
    index.build(np.arange(N), X * lengths)
    assert (index._codes == built("cosine")._codes).mean() > 0.999
    error = ((rounded(index) - normalize(X)) ** 2).sum(axis=1).mean()
    assert error < 0.2


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("metric", METRICS)
def test_a_zero_vector(metric, storage):
    vectors = X.copy()
    vectors[7] = 0
    index = IVFPQIndex(DIM, metric, CELLS, CELLS, M, storage=storage)
    index.build(np.arange(N), vectors)
    ids, dists = index.search_batch(np.vstack([QUERIES, np.zeros((1, DIM))]), 10)
    assert np.isfinite(dists).all() and (ids >= 0).all()
    if metric == "cosine":  # it is similar to nothing
        far = index.search(QUERIES[0], N, rerank=0)
        assert far[1][far[0].tolist().index(7)] == pytest.approx(1, abs=0.2)


def test_a_build_that_fails_keeps_the_old_index():
    index = built()
    before = index.search_batch(QUERIES, 10)
    broken = X.copy()
    broken[5, 3] = np.nan
    for ids, vectors in ((np.arange(N), broken), (np.zeros(N, dtype=int), X), ([], X[:0])):
        with pytest.raises(ValueError):
            index.build(ids, vectors)
    with pytest.raises(ValueError):
        index.add([N + 1, 3], X[:2])  # 3 is taken
    assert len(index) == len(index._codes) == N
    for a, b in zip(before, index.search_batch(QUERIES, 10), strict=True):
        np.testing.assert_array_equal(a, b)


def test_settings_that_make_no_sense():
    for m in (5, 7, 48):
        with pytest.raises(ValueError, match=f"m must divide dim = 24, got {m}; possible"):
            IVFPQIndex(DIM, m=m)
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(ValueError, match="m must"):
            IVFPQIndex(DIM, m=bad)
    for bad in (0, 255, 300.0):
        with pytest.raises(ValueError, match="pq_train_size must be an integer >= 256"):
            IVFPQIndex(DIM, m=M, pq_train_size=bad)
    with pytest.raises(ValueError, match="use PQIndex"):
        IVFPQIndex(DIM, m=M, storage="pq")
    with pytest.raises(ValueError, match="unknown storage 'int4'"):
        IVFPQIndex(DIM, m=M, storage="int4")
    with pytest.raises(RuntimeError, match="call build"):
        IVFPQIndex(DIM, m=M).add([1], X[:1])


def test_settings_and_codes_are_saved(tmp_path):
    index = built(rerank=33, pq_train_size=400, seed=2)
    index.save(tmp_path / "idx")
    loaded = IVFPQIndex.load(tmp_path / "idx")
    assert (loaded.m, loaded.rerank, loaded.nprobe, loaded.nlist) == (M, 33, CELLS, CELLS)
    assert (loaded._pq, loaded._seed, loaded.storage) == (PQSettings(M, 400, 2), 2, "int8")
    loaded.build(np.arange(N), X)  # so it builds the same index again
    np.testing.assert_array_equal(loaded._codes, index._codes)
    with pytest.raises(IndexFileError, match="ivfpq"):
        IVFIndex.load(tmp_path / "idx")


def test_damaged_codes_are_noticed(tmp_path):
    index = built(n=40, nlist=4)  # 40 centroids per piece: the code 40 does not exist
    for name, change, message in (
        ("pq_codes", lambda a: a + np.uint8(40), "pq_codes.npy holds the number of a centroid"),
        ("pq_codes", lambda a: a[:, :-1], "pq_codes"),
        ("pq_sq_norms", lambda a: a[:-1], "pq_sq_norms"),
        ("pq_codebooks", lambda a: a[:-1], "pq_codebooks"),
        ("pq_codebooks", lambda a: a * np.nan, "finite"),
    ):
        index.save(tmp_path / "idx")
        file = tmp_path / "idx" / f"{name}.npy"
        np.save(file, change(np.load(file)))
        with pytest.raises(IndexFileError, match=message):
            IVFPQIndex.load(tmp_path / "idx")


def test_through_the_engine():
    engine = VectorForge.create(DIM * 2, index="ivfpq")  # m = 16 divides 48
    wide = np.hstack([X, X])
    engine.index.build(np.arange(N), wide)
    assert engine.search(wide[11], k=3)[0].id == 11
    with pytest.raises(ValueError, match="m must divide"):
        VectorForge.create(DIM + 1, index="ivfpq")


# --- IVF with int8 vectors --------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_ivf_with_int8_and_all_cells_is_brute_force_with_int8(metric):
    ivf, flat = IVFIndex(DIM, metric, CELLS, CELLS, storage="int8"), FlatIndex(DIM, metric, storage="int8")
    for index in (ivf, flat):
        index.build(np.arange(2_000), X[:2_000])
        index.add(np.arange(2_000, N), X[2_000:])
    (ids, dists), (true_ids, true_dists) = (i.search_batch(QUERIES, 10) for i in (ivf, flat))
    np.testing.assert_allclose(dists, true_dists, rtol=1e-4, atol=1e-5)
    assert (ids == true_ids).mean() > 0.99  # rounded vectors can be at the same distance
    plain = IVFIndex(DIM, metric, CELLS)
    plain.build(np.arange(2_000), X[:2_000])
    np.testing.assert_array_equal(ivf.centroids, plain.centroids)  # found with exact vectors
    assert ivf.storage == "int8" and ivf._store.data.dtype == np.uint8


def test_the_store_without_vectors_keeps_ids_and_lengths():
    store = VectorStore(DIM, storage="none", initial_capacity=2)
    store.add_batch([5, 6, 7], X[:3])
    np.testing.assert_allclose(store.sq_norms, (X[:3] ** 2).sum(axis=1), rtol=1e-5)
    store.delete([6])
    store.compact()
    assert store.row_to_id.tolist() == [5, 7] and store.data.nbytes == 0
