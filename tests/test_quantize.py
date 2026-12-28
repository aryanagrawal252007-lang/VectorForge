"""Tests for int8 storage: ScalarQuantizer, the store that keeps its codes, Flat and HNSW on them.

test_persistence.py and test_threads.py run their tests on int8 indexes too.
"""

import json

import numpy as np
import pytest

from vectorforge.datasets import make_clustered
from vectorforge.evaluation import recall_at_k
from vectorforge.indexes.flat import _FEW_QUERIES, FlatIndex, _code_dots
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.metrics import distance, normalize
from vectorforge.quantize import ScalarQuantizer
from vectorforge.store import VectorStore

METRICS = ["l2", "cosine", "dot"]
N, DIM = 3_000, 24
DATA = make_clustered(N, DIM, n_queries=60, seed=2)
X, QUERIES = DATA.vectors, DATA.queries

try:
    import numba  # noqa: F401
except ImportError:
    COMPILED = [False]
else:
    COMPILED = [False, True]

KINDS = {"flat": lambda metric, **options: FlatIndex(DIM, metric, **options)} | {
    f"hnsw, {'compiled' if c else 'python'}": lambda metric, c=c, **options: HNSWIndex(
        DIM, metric, m=8, ef_construction=40, ef_search=400, compiled=c, **options
    )
    for c in COMPILED
}


def built(kind, metric="l2", n=300, storage="int8"):
    index = KINDS[kind](metric, storage=storage)
    index.build(np.arange(n), X[:n])
    return index


def best_of(index, rows, k=10):
    """Exact search over what the index really holds: the vectors its codes stand for."""
    flat = FlatIndex(DIM, index.metric)
    flat.build(index._store.row_to_id[rows], index._store.take(rows))
    return flat.search_batch(QUERIES, k)


def assert_same(got, expected):
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_allclose(got[1], expected[1], rtol=1e-4, atol=1e-4)


# --- the levels ------------------------------------------------------------------------------


def test_the_example_from_the_lesson():
    """Values from -2.0 to 3.1: a step of 0.02, and 0.537 becomes code 127, which means 0.54."""
    levels = ScalarQuantizer.train(np.array([[-2.0], [3.1], [1.0]], dtype=np.float32))
    assert levels.step[0] == pytest.approx(0.02)
    codes = levels.encode(np.array([[-2.0], [0.537], [3.1]], dtype=np.float32))
    assert codes.dtype == np.uint8 and codes.ravel().tolist() == [0, 127, 255]
    np.testing.assert_allclose(levels.decode(codes).ravel(), [-2.0, 0.54, 3.1], atol=1e-6)
    # q . x without decoding x: -6 + 0.02 * 127 + 0.04 * 150 = 2.54
    weights, offsets = ScalarQuantizer([-2, -2], [0.02, 0.02]).weights(np.float32([[1, 2]]))
    assert offsets[0] + weights[0] @ [127, 150] == pytest.approx(2.54, abs=1e-5)


def test_an_error_is_at_most_half_a_step_and_usually_less():
    levels = ScalarQuantizer.train(X)
    steps = (levels.decode(levels.encode(X)) - X) / levels.step
    assert np.abs(steps).max() <= 0.5 + 1e-3  # 1e-3: float32 rounding
    # An error that is equally likely everywhere from -1/2 to 1/2 has a root mean square of
    # 1 / sqrt(12) = 0.289.
    assert np.sqrt((steps**2).mean()) == pytest.approx(12**-0.5, abs=0.005)


def test_every_dimension_has_its_own_steps():
    data = X[:, :2] * np.float32([1, 1000])
    levels = ScalarQuantizer.train(data)
    errors = np.abs(levels.decode(levels.encode(data)) - data).max(axis=0)
    assert errors[0] <= levels.step[0] / 2 + 1e-5 < 0.05 and errors[1] > 1


def test_values_outside_the_range_are_cut_off():
    levels = ScalarQuantizer.train(np.float32([[0], [10]]))
    codes = levels.encode(np.float32([[-5], [-1e30], [10.01], [1e30]]))
    assert codes.ravel().tolist() == [0, 0, 255, 255]


def test_a_dimension_with_one_value_only():
    levels = ScalarQuantizer.train(np.float32([[7, 1], [7, 2]]))
    decoded = levels.decode(levels.encode(np.float32([[7, 1], [7, 2], [9, 2]])))
    np.testing.assert_allclose(decoded, [[7, 1], [7, 2], [7, 2]])


def test_bad_levels_are_refused():
    with pytest.raises(ValueError, match="at least one vector"):
        ScalarQuantizer.train(np.empty((0, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        ScalarQuantizer([0, np.nan], [1, 1])
    with pytest.raises(ValueError, match="negative"):
        ScalarQuantizer([0, 0], [1, -1])
    with pytest.raises(ValueError, match="read-only"):
        ScalarQuantizer([0], [1]).low[0] = 3


# --- the store -------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_the_store_keeps_codes_and_gives_back_rounded_vectors(metric):
    store = VectorStore(DIM, metric, storage="int8")
    store.add_batch(np.arange(N), X, train=True)
    original = normalize(X) if metric == "cosine" else X
    assert store.data.dtype == np.uint8 and store.vectors.dtype == np.float32
    assert np.abs(store.vectors - original).max() < store.quantizer.step.max()
    np.testing.assert_array_equal(store.get(17), store.vectors[17])
    if metric == "cosine":  # rounding changes the length, and that is corrected
        np.testing.assert_allclose(np.linalg.norm(store.vectors, axis=1), 1, atol=1e-6)


def test_a_zero_vector_stays_unrelated_to_everything():
    """It has no direction, but what it is rounded to may have one."""
    index = FlatIndex(DIM, "cosine", storage="int8")
    index.build(np.arange(101), np.vstack([X[:100], np.zeros((1, DIM), dtype=np.float32)]))
    ids, dists = index.search_batch(QUERIES, 101)
    assert np.abs(dists[ids == 100] - 1).max() < 0.05


@pytest.mark.parametrize("kind", KINDS)
def test_nothing_can_be_added_before_a_build(kind):
    index = KINDS[kind]("l2", storage="int8")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="call build"):
            index.add([1], X[:1])
        assert len(index) == 0
        index.build([], X[:0])  # no vectors, so still no range
    index.build([1], X[:1])
    index.add([2], X[1:2])
    assert len(index) == 2


def test_an_unknown_storage_is_refused():
    for make in (VectorStore, FlatIndex, HNSWIndex):
        with pytest.raises(ValueError, match="unknown storage 'int4'"):
            make(DIM, storage="int4")


def test_a_failed_build_keeps_the_old_index():
    index = built("flat")
    before = index.search_batch(QUERIES, 5)
    with pytest.raises(ValueError, match="more than once"):
        index.build([1, 1], X[:2] * 100)
    after = index.search_batch(QUERIES, 5)
    assert before[1].tobytes() == after[1].tobytes()


def test_memory():
    n = 2_048  # no spare rows
    small, large = built("flat", n=n), built("flat", n=n, storage="float32")
    assert large.nbytes - small.nbytes == n * DIM * 3 - 2 * DIM * 4  # low and step
    assert (small.storage, large.storage) == ("int8", "float32")


# --- searching -------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("n_queries", [1, _FEW_QUERIES, _FEW_QUERIES + 1, 60])
def test_distances_are_those_to_the_rounded_vectors(metric, n_queries):
    """However many queries there are: few and many take different code paths."""
    index = built("flat", metric, n=2_500)  # more than two blocks of _BLOCK_ROWS
    ids, dists = index.search_batch(QUERIES[:n_queries], 2_500)
    expected = distance(QUERIES[:n_queries], index._store.vectors, metric)
    np.testing.assert_allclose(dists, np.take_along_axis(expected, ids, 1), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(True not in COMPILED, reason="needs Numba")
def test_both_ways_to_multiply_with_codes():
    levels = ScalarQuantizer.train(X)
    codes = levels.encode(X)
    expected = QUERIES.astype(np.float64) @ levels.decode(codes).T
    for compiled in (True, False):
        got = _code_dots(QUERIES, codes, levels, compiled=compiled)
        np.testing.assert_allclose(got, expected, atol=2e-4)


@pytest.mark.parametrize("metric", METRICS)
def test_brute_force_on_codes_finds_nearly_all_true_neighbours(metric):
    true = built("flat", metric, N, "float32").search_batch(QUERIES, 10)[0]
    ids = built("flat", metric, N).search_batch(QUERIES, 20)[0]
    assert recall_at_k(ids[:, :10], true, 10) > 0.95
    assert all(set(t) <= set(found) for t, found in zip(true.tolist(), ids.tolist(), strict=True))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "flat"])
def test_hnsw_on_codes_finds_what_brute_force_on_codes_finds(kind, metric):
    index = built(kind, metric)
    assert_same(index.search_batch(QUERIES, 10), best_of(index, np.arange(300)))


@pytest.mark.skipif(True not in COMPILED, reason="needs Numba")
@pytest.mark.parametrize("metric", METRICS)
def test_compiled_and_python_build_the_same_graph(metric):
    a, b = built("hnsw, compiled", metric), built("hnsw, python", metric)
    for gone in (np.arange(0), np.arange(0, 300, 7)):  # deleting repairs the same lists too
        for index in (a, b):
            index.delete(gone, auto_compact=False)
        for node in np.setdiff1d(np.arange(300), gone):
            assert set(a.graph.neighbors(node, 0)) == set(b.graph.neighbors(node, 0))


# --- changing the index ----------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_delete_filter_compact_and_add(kind, metric):
    index = built(kind, metric)
    levels = index._store.quantizer
    index.delete(np.arange(0, 300, 5), auto_compact=False)
    left = np.flatnonzero(np.arange(300) % 5)
    assert_same(index.search_batch(QUERIES, 10), best_of(index, left))
    for step in (2, 40):  # many vectors pass, then so few that HNSW uses brute force
        got = index.search_batch(QUERIES, 5, allowed=index.allow(left[::step]))
        assert_same(got, best_of(index, left[::step], 5))
    before = index.search_batch(QUERIES, 10)
    index.compact()
    assert_same(index.search_batch(QUERIES, 10), before)
    index.add(np.arange(1_000, 1_050), X[300:350])
    assert index._store.quantizer is levels  # fixed by build
    assert_same(index.search_batch(QUERIES, 10), best_of(index, np.arange(290)))


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_adding_after_loading_is_the_same_as_never_saving(tmp_path, kind, metric, mmap):
    """The later vectors have a wider range, which must not change the levels."""
    index = built(kind, metric)
    index.save(tmp_path / "idx")
    names = {file.stem for file in (tmp_path / "idx").glob("*.npy")}
    assert {"codes", "code_low", "code_step"} <= names and "vectors" not in names
    # The same version of HNSW's loops: the other one differs in the last digit of a distance.
    options = {} if kind == "flat" else {"compiled": index.compiled}
    loaded = type(index).load(tmp_path / "idx", mmap=mmap, **options)
    assert loaded.storage == "int8"
    for each in (index, loaded):
        each.add(np.arange(300, 400), X[300:400] * 3)
    np.testing.assert_array_equal(loaded._store.data, index._store.data)
    for a, b in zip(loaded.search_batch(QUERIES, 10), index.search_batch(QUERIES, 10), strict=True):
        assert a.tobytes() == b.tobytes()


def test_files_from_before_int8_can_be_read(tmp_path):
    index = built("flat", storage="float32")
    index.save(tmp_path / "idx")
    file = tmp_path / "idx" / "header.json"
    header = json.loads(file.read_text())
    del header["storage"]
    file.write_text(json.dumps(header))
    loaded = FlatIndex.load(tmp_path / "idx")
    assert loaded.storage == "float32"
    assert_same(loaded.search_batch(QUERIES, 5), index.search_batch(QUERIES, 5))
