"""The compiled HNSW loops against the Python ones: same links, same results, for every metric
and selection rule. test_hnsw.py runs its own tests on both versions as well."""

import ast
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")

import vectorforge.indexes
from vectorforge.datasets import make_clustered, make_random
from vectorforge.indexes import hnsw_fast
from vectorforge.indexes.flat import store_distances
from vectorforge.indexes.hnsw import HNSWIndex, search_layer
from vectorforge.metrics import normalize, squared_norms

METRICS = ["l2", "cosine", "dot"]


def both(dim, vectors, *, first=None, **kwargs):
    """(python, compiled) indexes over the same vectors; with `first`, the rest is added later."""
    indexes = []
    for compiled in (False, True):
        index = HNSWIndex(dim, compiled=compiled, **kwargs)
        cut = len(vectors) if first is None else first
        index.build(np.arange(cut), vectors[:cut])
        if cut < len(vectors):
            index.add(np.arange(cut, len(vectors)), vectors[cut:])
        assert index.compiled is compiled
        indexes.append(index)
    return indexes


def lists(index):
    """Every neighbour list of the graph, in stored order."""
    graph = index.graph
    return [
        graph.neighbors(node, layer).tolist()
        for node in range(len(graph))
        for layer in range(graph.levels[node] + 1)
    ]


def whole_numbers(n, dim, seed):
    """Vectors of small whole numbers: every float32 distance is exact, whatever the order of
    the sum, so nothing may differ. Many distances tie, and some vectors are equal."""
    return np.random.default_rng(seed).integers(-2, 3, size=(n, dim)).astype(np.float32)


# --- the same graph ----------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["l2", "dot"])  # cosine divides by the length: never exact
@pytest.mark.parametrize("selection", ["heuristic", "simple"])
def test_check_lists_are_identical_when_distances_are_exact(metric, selection):
    vectors = whole_numbers(500, 6, seed=1)
    assert len(np.unique(vectors, axis=0)) < 500  # there are equal vectors to break ties on
    python, compiled = both(
        6, vectors, first=300, metric=metric, selection=selection, m=4, ef_construction=20
    )
    assert lists(compiled) == lists(python)
    assert compiled.graph.entry_point == python.graph.entry_point
    a = python.search_batch(vectors[:50] + 1, 10, ef_search=30)
    b = compiled.search_batch(vectors[:50] + 1, 10, ef_search=30)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("make", [make_clustered, make_random])
def test_check_links_are_the_same_on_real_valued_data(metric, make):
    """Rounding may swap two neighbours at almost equal distance inside a list. The walk does
    not depend on that order, so what must match is which nodes are linked."""
    ds = make(600, 32, n_queries=40, seed=2)
    python, compiled = both(32, ds.vectors, metric=metric, m=8, ef_construction=40)
    assert [set(ids) for ids in lists(compiled)] == [set(ids) for ids in lists(python)]
    a, b = python.search_batch(ds.queries, 10), compiled.search_batch(ds.queries, 10)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=1e-5, atol=1e-5)


def test_arrays_that_grow_during_add_stay_in_step():
    vectors = whole_numbers(150, 5, seed=3)
    python, compiled = both(5, vectors, first=1, m=3, ef_construction=8)  # capacity 1, 2, 4, ...
    assert lists(compiled) == lists(python)
    assert [len(seen.marks) >= 150 for seen in compiled._marks] == [True]


# --- the pieces --------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_distance_to_agrees_with_store_distances(metric):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 37)).astype(np.float32)  # 37: SIMD leaves a remainder to add
    X[7] = 0
    query = rng.normal(size=37).astype(np.float32)
    if metric == "cosine":
        X = normalize(X)
    sq_norms = squared_norms(X)
    expected = store_distances(query[None], X, sq_norms, metric)[0]
    q = normalize(query) if metric == "cosine" else query
    none = np.empty(0, dtype=np.float32)
    space = hnsw_fast.Space(X, sq_norms, hnsw_fast.METRIC_CODES[metric], none, none)
    prepared = hnsw_fast.make_query(q, float(squared_norms(q)), space)
    got = [hnsw_fast.distance_to(prepared, space, row) for row in range(50)]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_l2_distance_to_itself_is_never_negative():
    X = np.random.default_rng(5).normal(scale=100, size=(200, 64)).astype(np.float32)
    none = np.empty(0, dtype=np.float32)
    space = hnsw_fast.Space(X, squared_norms(X), hnsw_fast.L2, none, none)
    for i, x in enumerate(X):
        query = hnsw_fast.make_query(x, float(squared_norms(x)), space)
        assert hnsw_fast.distance_to(query, space, i) >= 0
        assert hnsw_fast.distance_between(space, i, i) >= 0


@pytest.mark.parametrize("ef", [1, 3, 25, 400])
def test_walk_layer_returns_what_search_layer_returns(ef):
    vectors = whole_numbers(400, 6, seed=6)
    index = HNSWIndex(6, m=4, ef_construction=20, compiled=True)
    index.build(np.arange(400), vectors)
    entry = np.array([5, 9, 5])  # one of them twice, and more of them than ef = 1 has room for
    for query in vectors[:20] + 1:
        expected = search_layer(index.graph, index._distances_to(query), entry, ef, 0)
        with index._borrow_marks() as seen:
            space, graph = index._compiled_state()
            prepared = hnsw_fast.make_query(query, float(query @ query), space)
            got = hnsw_fast.walk_layer(prepared, space, graph, seen, entry, ef, 0)
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])


def test_a_very_large_ef_costs_no_more_memory_than_the_graph():
    index = HNSWIndex(6, m=4, ef_construction=20, compiled=True)
    index.build(np.arange(50), whole_numbers(50, 6, seed=11))
    ids, _ = index.search(np.zeros(6), 60, ef_search=10**12)
    assert sorted(ids.tolist()) == [-1] * 10 + list(range(50))


def test_marks_are_wiped_when_the_walk_numbers_run_out():
    """Old marks must not look like marks of a new walk after the counter starts again."""
    ds = make_random(300, 16, n_queries=20, seed=7)
    index = HNSWIndex(16, m=6, ef_construction=30, compiled=True)
    index.build(np.arange(300), ds.vectors)
    expected = index.search_batch(ds.queries, 10)
    (seen,) = index._marks  # one thread has used one set of them
    seen.marks[:] = 3  # "seen by walk 3", long ago
    seen.walk[0] = 2**31 - 3
    got = index.search_batch(ds.queries, 10)
    np.testing.assert_array_equal(got[0], expected[0])
    assert 0 < seen.walk[0] < 1000


def test_queries_in_any_layout_and_dtype_give_the_same_answer():
    ds = make_random(200, 16, n_queries=10, seed=8)
    index = HNSWIndex(16, compiled=True)
    index.build(np.arange(200), ds.vectors)
    expected = index.search_batch(ds.queries, 5)[0]
    read_only = ds.queries.copy()
    read_only.flags.writeable = False
    for queries in (np.asfortranarray(ds.queries), ds.queries.astype(np.float64), read_only):
        np.testing.assert_array_equal(index.search_batch(queries, 5)[0], expected)


def test_an_index_survives_pickling():
    """Sending an index to another process pickles it, and a module cannot be pickled."""
    ds = make_random(100, 8, n_queries=5, seed=10)
    index = HNSWIndex(8, compiled=True)
    index.build(np.arange(100), ds.vectors)
    copy = pickle.loads(pickle.dumps(index))
    assert copy.compiled
    np.testing.assert_array_equal(copy.search_batch(ds.queries, 5)[0],
                                  index.search_batch(ds.queries, 5)[0])  # fmt: skip


def test_no_comprehensions_in_compiled_code():
    """Numba 0.68 on Python 3.14 silently dropped _link_back's writes to the graph when the
    function contained a list comprehension (DESIGN.md, step 19)."""
    tree = ast.parse(Path(hnsw_fast.__file__).read_text(encoding="utf-8"))
    kinds = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    assert not [node.lineno for node in ast.walk(tree) if isinstance(node, kinds)]


# --- choosing the version ----------------------------------------------------------------


def test_compiled_is_the_default_when_numba_is_installed():
    assert HNSWIndex(8).compiled
    assert not HNSWIndex(8, compiled=False).compiled


def test_without_numba_the_python_version_is_used(monkeypatch):
    monkeypatch.setitem(sys.modules, "vectorforge.indexes.hnsw_fast", None)  # import fails
    monkeypatch.delattr(vectorforge.indexes, "hnsw_fast")
    index = HNSWIndex(8)
    assert not index.compiled
    vectors = whole_numbers(30, 8, seed=9)
    index.build(np.arange(30), vectors)
    assert index.search(vectors[4], 1)[1][0] == 0
    with pytest.raises(ImportError, match=r"vectorforge\[fast\]"):
        HNSWIndex(8, compiled=True)


def test_compiled_must_be_a_bool_or_none():
    with pytest.raises(ValueError, match="compiled"):
        HNSWIndex(8, compiled="yes")
