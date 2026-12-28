"""Tests for Product Quantization: ProductQuantizer, the store that keeps its codes, and PQIndex.

test_persistence.py and test_threads.py run their tests on PQIndex too.
"""

import json

import numpy as np
import pytest

from vectorforge.datasets import make_clustered, make_random
from vectorforge.engine import VectorForge
from vectorforge.indexes.flat import _BLOCK_ROWS, FlatIndex, _table_sums
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.kmeans import kmeans
from vectorforge.indexes.pq import PQIndex
from vectorforge.metrics import distance
from vectorforge.persistence import HEADER, IndexFileError
from vectorforge.quantize import PQSettings, ProductQuantizer
from vectorforge.store import VectorStore

METRICS = ["l2", "cosine", "dot"]
N, DIM, M = 2_500, 24, 6
DATA = make_clustered(N, DIM, n_queries=60, seed=4)
X, QUERIES = DATA.vectors, DATA.queries

try:
    import numba  # noqa: F401
except ImportError:
    COMPILED = False
else:
    COMPILED = True


def built(metric="l2", n=N, m=M, **settings):
    index = PQIndex(DIM, metric, m, **settings)
    index.build(np.arange(n), X[:n])
    return index


def best_of(index, rows, k=10):
    """Exact search over the vectors that the codes in these rows stand for."""
    distances = distance(QUERIES, index._store.take(rows), index.metric)
    return np.sort(distances, axis=1)[:, :k]


def assert_best(index, rows, found, k=10):
    """Different vectors can have the same code and so the same distance: compare distances, and
    check that every id belongs to its distance."""
    ids, dists = found
    np.testing.assert_allclose(dists, best_of(index, rows, k), rtol=1e-4, atol=1e-4)
    stored = np.stack([index._store.get(i) for i in ids.ravel().tolist()])
    stored = stored.reshape(*ids.shape, -1)
    for query, vectors, d in zip(QUERIES, stored, dists, strict=True):
        np.testing.assert_allclose(distance(query, vectors, index.metric), d, rtol=1e-4, atol=1e-4)
    assert set(ids.ravel().tolist()) <= set(index._store.row_to_id[rows].tolist())
    assert all(len(set(row)) == k for row in ids.tolist())


# --- the quantizer -----------------------------------------------------------------------------


def test_the_example_from_the_lesson():
    quantizer = ProductQuantizer(np.float32([[[0, 0], [1, 0], [0, 1]], [[4, 3], [0, 0], [1, 5]]]))
    codes = quantizer.encode(np.float32([[1.1, 0.2, 4.0, 2.9]]))
    assert codes.dtype == np.uint8 and codes.tolist() == [[1, 0]]
    assert quantizer.decode(codes).tolist() == [[1, 0, 4, 3]]
    tables = quantizer.tables(np.float32([[1, 1, 4, 1]]), "l2")
    assert tables.tolist() == [[[2, 1, 1], [4, 17, 25]]]
    assert _table_sums(tables, codes).tolist() == [[5]]  # the true squared distance is 4.26
    dots = quantizer.tables(np.float32([[1, 1, 4, 1]]), "dot")
    assert dots.tolist() == [[[0, 1, 1], [19, 0, 9]]]


def test_every_piece_gets_its_nearest_centroid():
    quantizer = ProductQuantizer.train(X, PQSettings(M))
    codes, d = quantizer.encode(X[:200]), DIM // M
    for j in range(M):
        gaps = X[:200, None, j * d : (j + 1) * d] - quantizer.codebooks[j]
        np.testing.assert_array_equal(codes[:, j], (gaps**2).sum(axis=2).argmin(axis=1))


def test_the_centroids_are_those_of_our_kmeans_on_one_piece():
    quantizer = ProductQuantizer.train(X, PQSettings(M, train_size=N, seed=3))
    assert quantizer.codebooks.shape == (M, 256, DIM // M)
    piece = np.ascontiguousarray(X[:, 8:12])
    np.testing.assert_array_equal(quantizer.codebooks[2], kmeans(piece, 256, seed=3).centroids)


def test_more_pieces_make_a_smaller_error():
    errors = []
    for m in (1, 2, 4, 8, 24):
        quantizer = ProductQuantizer.train(X, PQSettings(m))
        errors.append(float(((quantizer.decode(quantizer.encode(X)) - X) ** 2).sum(axis=1).mean()))
    assert errors == sorted(errors, reverse=True) and errors[-1] < errors[0] / 100


def test_the_centroids_come_from_a_sample_of_train_size_vectors():
    rows = np.sort(np.random.default_rng(7).choice(N, size=300, replace=False))
    expected = kmeans(np.ascontiguousarray(X[rows, 4:8]), 256, seed=7).centroids
    quantizer = ProductQuantizer.train(X, PQSettings(M, train_size=300, seed=7))
    np.testing.assert_array_equal(quantizer.codebooks[1], expected)


def test_fewer_vectors_than_centroids():
    """Then every vector is a centroid, and nothing is rounded."""
    index = built(n=40)
    assert index._store.quantizer.k == 40
    np.testing.assert_array_equal(index._store.vectors, X[:40])
    index.add(np.arange(40, 80), X[40:80])
    assert_best(index, np.arange(80), index.search_batch(QUERIES, 10))


def test_for_cosine_vectors_are_normalised_before_training_and_encoding():
    """So their lengths change nothing. What the codes stand for is shorter than 1 on average, and
    single ones are shorter or longer."""
    lengths = np.random.default_rng(0).uniform(0.1, 50, size=(N, 1)).astype(np.float32)
    index, same = built("cosine", n=2_000), PQIndex(DIM, "cosine", M)
    same.build(np.arange(2_000), X[:2_000] * lengths[:2_000])
    for each, scale in ((index, 1), (same, lengths[2_000:])):
        each.add(np.arange(2_000, N), X[2_000:] * scale)
    np.testing.assert_allclose(same._store.quantizer.codebooks, index._store.quantizer.codebooks,
                               atol=1e-5)  # fmt: skip
    assert (same._store.data == index._store.data).mean() > 0.999
    decoded = index._store.quantizer.decode(index._store.data)
    lengths = np.linalg.norm(decoded, axis=1)
    assert lengths.min() < 0.9 and lengths.max() > 1.1 and (lengths**2).mean() < 0.99
    np.testing.assert_allclose(lengths**2, index._store.sq_norms, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(index._store.vectors, axis=1), 1, atol=1e-6)


def test_vectors_that_are_all_equal():
    index = PQIndex(DIM, m=M)
    index.build(np.arange(300), np.tile(X[:1], (300, 1)))
    np.testing.assert_allclose(index.search(X[0], 3)[1], 0, atol=1e-4)


def test_bad_codebooks_are_refused():
    for bad in (np.zeros((2, 3)), np.zeros((2, 257, 1)), np.zeros((2, 0, 1))):
        with pytest.raises(ValueError, match="shape"):
            ProductQuantizer(bad)
    with pytest.raises(ValueError, match="finite"):
        ProductQuantizer(np.full((1, 2, 2), np.nan))
    with pytest.raises(ValueError, match="at least one vector"):
        ProductQuantizer.train(X[:0], PQSettings(M))


# --- distances ---------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("m", [1, 6, 24])
def test_adc_is_the_distance_to_the_decoded_vector(metric, m):
    index = built(metric, m=m)
    assert_best(index, np.arange(N), index.search_batch(QUERIES, 10))
    ids, dists = index.search_batch(QUERIES, N)
    expected = distance(QUERIES, index._store.vectors, metric)
    np.testing.assert_allclose(dists, np.take_along_axis(expected, ids, 1), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not COMPILED, reason="needs Numba")
def test_compiled_and_numpy_add_up_the_same_numbers():
    rng = np.random.default_rng(0)
    tables = rng.normal(size=(5, 7, 256)).astype(np.float32)
    codes = rng.integers(0, 256, size=(2 * _BLOCK_ROWS + 3, 7), dtype=np.uint8)
    sums = [_table_sums(tables, codes, compiled=c) for c in (True, False)]
    assert sums[0].tobytes() == sums[1].tobytes()
    slow = sum(tables[3, j, codes[1_500, j]].astype(float) for j in range(7))
    assert sums[0][3, 1_500] == pytest.approx(slow, abs=1e-5)


def test_the_correlation_with_the_true_distances():
    """The plan's check, > 0.9, and why it is not enough: it mostly tells clusters apart. Among the
    nearest vectors, whose order decides the recall, it is much lower."""
    data = make_clustered(5_000, 64, n_queries=20, seed=1)
    index = PQIndex(64, m=8)
    index.build(np.arange(5_000), data.vectors)
    true = distance(data.queries, data.vectors, "l2")
    ids, dists = index.search_batch(data.queries, 5_000)
    estimated = np.empty_like(true)
    np.put_along_axis(estimated, ids, dists, axis=1)
    assert np.corrcoef(true.ravel(), estimated.ravel())[0, 1] > 0.9
    near = np.argsort(true, axis=1)[:, :40]  # inside one cluster of 50
    inside = [np.corrcoef(t[i], e[i])[0, 1] for t, e, i in zip(true, estimated, near, strict=True)]
    assert np.mean(inside) < 0.8


@pytest.mark.parametrize("metric", METRICS)
def test_the_true_neighbours_are_among_the_best_few_hundred(metric):
    data = make_random(5_000, 32, n_queries=50, seed=2)  # without clusters, which make it easy
    flat, index = FlatIndex(32, metric), PQIndex(32, metric, m=8)
    for each in (flat, index):
        each.build(np.arange(5_000), data.vectors)
    true = flat.search_batch(data.queries, 10)[0]
    found = index.search_batch(data.queries, 500)[0]
    assert np.mean([np.isin(t, f).mean() for t, f in zip(true, found, strict=True)]) > 0.95


# --- the index -----------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_delete_filter_compact_and_add(metric):
    index = built(metric, n=600)
    quantizer = index._store.quantizer
    index.delete(np.arange(0, 600, 7), auto_compact=False)
    left = np.flatnonzero(np.arange(600) % 7)
    assert_best(index, left, index.search_batch(QUERIES, 10))
    for step in (2, 30):
        got = index.search_batch(QUERIES, 10, allowed=index.allow(left[::step]))
        assert_best(index, left[::step], got)
    before = index.search_batch(QUERIES, 10)
    index.compact()
    after = index.search_batch(QUERIES, 10)
    assert before[1].tobytes() == after[1].tobytes()
    index.add(np.arange(1_000, 1_100), X[600:700])
    assert index._store.quantizer is quantizer  # fixed by build
    assert_best(index, np.arange(len(left) + 100), index.search_batch(QUERIES, 10))


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("metric", METRICS)
def test_adding_after_loading_is_the_same_as_never_saving(tmp_path, metric, mmap):
    index = built(metric, n=600, train_size=400, seed=9)
    index.save(tmp_path / "idx")
    loaded = PQIndex.load(tmp_path / "idx", mmap=mmap)
    assert (loaded.m, loaded.train_size, loaded.storage) == (M, 400, "pq")
    for each in (index, loaded):
        each.add(np.arange(600, 700), X[600:700] * 3)
    for a, b in zip(loaded.search_batch(QUERIES, 10), index.search_batch(QUERIES, 10), strict=True):
        assert a.tobytes() == b.tobytes()
    for each in (index, loaded):  # the next build uses the same settings
        each.build(np.arange(900), X[:900])
    np.testing.assert_array_equal(loaded._store.data, index._store.data)


def test_memory():
    n = 2_048  # no spare rows
    index, flat = built(n=n), FlatIndex(DIM)
    flat.build(np.arange(n), X[:n])
    assert flat.nbytes - index.nbytes == n * (4 * DIM - M) - 256 * DIM * 4  # minus the centroids


def test_nothing_can_be_added_before_a_build():
    index = PQIndex(DIM, m=M)
    with pytest.raises(RuntimeError, match="call build"):
        index.add([1], X[:1])
    assert len(index) == 0 and (index.search(QUERIES[0], 3)[0] == -1).all()


def test_bad_settings():
    with pytest.raises(ValueError, match=r"m must divide dim = 24, got 5; possible: \[1, 2, 3, 4"):
        PQIndex(DIM, m=5)
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(ValueError, match="m must"):
            PQIndex(DIM, m=bad)
    for bad in (0, 255, 300.0, True, None):
        with pytest.raises(ValueError, match="train_size must be an integer >= 256"):
            PQIndex(DIM, m=M, train_size=bad)
    assert PQIndex(DIM, m=np.int64(6)).m == 6
    for make in (FlatIndex, HNSWIndex, VectorStore):
        with pytest.raises(ValueError, match="use PQIndex"):
            make(DIM, storage="pq")


def test_damaged_files_are_refused(tmp_path):
    index = built(n=60)  # 60 centroids per piece, so there are codes that mean nothing
    for name, change, message in (
        ("codes", lambda a: np.where(a == 3, 60, a).astype(np.uint8), "does not exist"),
        ("codes", lambda a: a[:, :-1], "codes.npy holds"),
        ("codebooks", lambda a: a[:-1], "codebooks.npy holds"),
        ("codebooks", lambda a: a[0], "shape"),
        ("codebooks", lambda a: a * np.nan, "finite"),
    ):
        index.save(tmp_path / "idx")
        file = tmp_path / "idx" / f"{name}.npy"
        np.save(file, change(np.load(file)))
        with pytest.raises(IndexFileError, match=message):
            PQIndex.load(tmp_path / "idx")
    index.save(tmp_path / "idx")
    header = json.loads((tmp_path / "idx" / HEADER).read_text())
    assert header["type"] == "pq" and header["pq"] == {"m": M, "train_size": 10_240, "seed": 0}
    for bad in ({"m": 0}, {"m": "6"}, {"m": 5}, {"rounds": 3}):
        (tmp_path / "idx" / HEADER).write_text(json.dumps(header | {"pq": header["pq"] | bad}))
        with pytest.raises(IndexFileError, match="damaged"):
            PQIndex.load(tmp_path / "idx")


def test_a_flat_index_and_a_pq_index_do_not_load_each_others_files(tmp_path):
    built(n=60).save(tmp_path / "pq")
    with pytest.raises(IndexFileError, match="'pq' index, not 'flat'"):
        FlatIndex.load(tmp_path / "pq")


def test_the_engine_can_use_it(tmp_path):
    engine = VectorForge.create(DIM * 2, index="pq")
    engine.index.build(np.arange(N), np.hstack([X, X]))
    engine.save(tmp_path / "idx")
    loaded = VectorForge.load(tmp_path / "idx")
    assert isinstance(loaded.index, PQIndex) and loaded.index.m == 16
    query = np.hstack([QUERIES[0], QUERIES[0]])
    assert [h.id for h in loaded.search(query, 5)] == [h.id for h in engine.search(query, 5)]
