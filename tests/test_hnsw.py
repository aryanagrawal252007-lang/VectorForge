"""Tests for HNSW search_layer: the lesson's 6-node graph turn by turn (the Check), properties
on random graphs, and edge cases."""

import itertools

import numpy as np
import pytest

from vectorforge.datasets import make_clustered, make_random
from vectorforge.indexes import hnsw as hnsw_module
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import (
    HNSWIndex,
    SearchStep,
    search_layer,
    select_heuristic,
    select_simple,
)
from vectorforge.indexes.hnsw_graph import LayeredGraph, draw_levels, level_multiplier


@pytest.fixture(params=["python", "compiled"], scope="module", autouse=True)
def version(request):
    """Run every test in this file with both versions of the inner loops: an index that does not
    ask for one gets this one. (Tests of search_layer itself simply run twice.)"""
    if request.param == "compiled":
        pytest.importorskip("numba")
    load = hnsw_module._load_compiled
    wanted = request.param == "compiled"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            hnsw_module, "_load_compiled", lambda asked: load(wanted if asked is None else asked)
        )
        yield request.param


# --- the 6-node graph from the lesson: query q = (0, 0), squared Euclidean distances ------

E, T, B, N, F, M = range(6)
POINTS = np.array([[4, 1], [2, 2], [3, -2], [1, -1], [5, 3], [0, -3]], dtype=np.float32)
LINKS = {E: [F, B, T], T: [E, F], B: [E, N, M], N: [B, M], F: [E, T], M: [B, N]}


def graph_from(links, levels=None, m=3):
    """A graph with the given lists on layer 0 (or {(node, layer): ids} when levels are given).

    Without levels, every node mentioned as a key or a neighbour exists, on layer 0 only.
    """
    if levels is None:
        n = 1 + max(max(links), *(max(ids, default=0) for ids in links.values()))
    else:
        n = len(levels)
    graph = LayeredGraph(m=m)
    for node in range(n):
        graph.add_node(0 if levels is None else levels[node])
    for key, ids in links.items():
        node, layer = key if levels is not None else (key, 0)
        graph.set_neighbors(node, layer, ids)
    return graph


class CountingDistances:
    """Squared Euclidean distances to `query`, remembering every node it was asked to score."""

    def __init__(self, points, query):
        self.points = np.asarray(points, dtype=np.float32)
        self.query = np.asarray(query, dtype=np.float32)
        self.scored = []

    def __call__(self, ids):
        self.scored.extend(ids.tolist())
        return ((self.points[ids] - self.query) ** 2).sum(axis=1)


def lesson_search(ef):
    distances = CountingDistances(POINTS, [0, 0])
    trace = []
    ids, dists = search_layer(graph_from(LINKS), distances, [E], ef, 0, trace=trace)
    return ids, dists, trace, distances.scored


def test_check_greedy_trace_ef_1():
    ids, dists, trace, scored = lesson_search(ef=1)
    assert trace == [
        SearchStep(E, False, [(8, T), (13, B)], [(8, T)]),
        SearchStep(T, False, [(13, B)], [(8, T)]),
        SearchStep(B, True, [], [(8, T)]),
    ]
    assert ids.tolist() == [T]  # stuck in the local minimum: the true nearest is N
    assert dists.tolist() == [8]
    assert sorted(scored) == [E, T, B, F]  # 4 distances, each once


def test_check_beam_trace_ef_2():
    ids, dists, trace, scored = lesson_search(ef=2)
    assert trace == [
        SearchStep(E, False, [(8, T), (13, B), (34, F)], [(8, T), (13, B)]),
        SearchStep(T, False, [(13, B), (34, F)], [(8, T), (13, B)]),
        SearchStep(B, False, [(2, N), (34, F)], [(2, N), (8, T)]),
        SearchStep(N, False, [(34, F)], [(2, N), (8, T)]),
        SearchStep(F, True, [], [(2, N), (8, T)]),
    ]
    assert ids.tolist() == [N, T]  # the true two nearest
    assert dists.tolist() == [2, 8]
    assert sorted(scored) == list(range(6))  # 6 distances, each once


def test_ef_3_finds_the_true_three_nearest():
    ids, dists, trace, _ = lesson_search(ef=3)
    assert ids.tolist() == [N, T, M]
    assert dists.tolist() == [2, 8, 9]
    assert trace[-1].stopped and trace[-1].node == F


def test_results_come_back_as_int64_ids_and_float32_distances():
    ids, dists, _, _ = lesson_search(ef=2)
    assert ids.dtype == np.int64 and dists.dtype == np.float32


def test_no_trace_gives_the_same_result():
    with_trace = lesson_search(ef=2)
    ids, dists = search_layer(graph_from(LINKS), CountingDistances(POINTS, [0, 0]), [E], 2, 0)
    assert ids.tolist() == with_trace[0].tolist()
    assert dists.tolist() == with_trace[1].tolist()


# --- properties on random graphs --------------------------------------------------------


def random_graph(rng, n, m):
    """n nodes on layer 0, each with a random one-way list of up to 2M other nodes."""
    graph = LayeredGraph(m=m)
    for _ in range(n):
        graph.add_node(0)
    for node in range(n):
        others = np.delete(np.arange(n), node)
        graph.set_neighbors(node, 0, rng.permutation(others)[: rng.integers(1, 2 * m + 1)])
    return graph


def exact_top(points, query, nodes, ef):
    """The ef nearest of `nodes` by (distance, node), computed directly."""
    nodes = np.asarray(sorted(set(nodes)))
    d = ((points[nodes] - query) ** 2).sum(axis=1)
    order = np.lexsort((nodes, d))[:ef]  # by distance, then by node
    return nodes[order].tolist(), d[order].tolist()


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("ef", [1, 5, 20])
def test_result_is_exactly_the_ef_nearest_of_the_visited_nodes(seed, ef):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(300, 8)).astype(np.float32)
    query = rng.normal(size=8).astype(np.float32)
    graph = random_graph(rng, 300, m=4)
    distances = CountingDistances(points, query)
    entry = rng.choice(300, size=3, replace=False)

    ids, dists = search_layer(graph, distances, entry, ef, 0)

    assert len(distances.scored) == len(set(distances.scored))  # nobody scored twice
    top_ids, top_d = exact_top(points, query, distances.scored, ef)
    assert ids.tolist() == top_ids
    np.testing.assert_allclose(dists, top_d, rtol=1e-6)


def test_complete_graph_gives_the_exact_nearest_from_any_entry_point():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(9, 4)).astype(np.float32)
    query = rng.normal(size=4).astype(np.float32)
    graph = graph_from({node: [x for x in range(9) if x != node] for node in range(9)}, m=4)
    for entry in range(9):
        ids, _ = search_layer(graph, CountingDistances(points, query), [entry], 4, 0)
        assert ids.tolist() == exact_top(points, query, range(9), 4)[0]


# --- behaviour -------------------------------------------------------------------------


def test_ties_go_to_the_lower_node_whatever_the_list_order():
    # node 0 at distance 10, nodes 1 and 2 both at distance 4
    points = np.array([[3, 1], [2, 0], [0, 2]], dtype=np.float32)
    for order in ([1, 2], [2, 1]):
        graph = graph_from({0: order})
        ids, dists = search_layer(graph, CountingDistances(points, [0, 0]), [0], 1, 0)
        assert ids.tolist() == [1] and dists.tolist() == [4]


def test_ef_above_the_reachable_count_returns_only_what_is_reachable():
    points = np.arange(10, dtype=np.float32).reshape(5, 2)
    graph = graph_from({0: [1], 1: [0, 2], 2: [1], 3: [4], 4: [3]})  # {0, 1, 2} and {3, 4}
    distances = CountingDistances(points, [0, 0])
    ids, _ = search_layer(graph, distances, [2], 10, 0)
    assert sorted(ids.tolist()) == [0, 1, 2]
    assert sorted(distances.scored) == [0, 1, 2]  # the other part is never even scored


def test_edges_are_one_way():
    points = np.array([[1, 0], [0, 0]], dtype=np.float32)  # node 1 is the query itself
    graph = graph_from({0: [1], 1: []})
    assert search_layer(graph, CountingDistances(points, [0, 0]), [0], 2, 0)[0].tolist() == [1, 0]
    assert search_layer(graph, CountingDistances(points, [0, 0]), [1], 2, 0)[0].tolist() == [1]


def test_search_on_layer_1_stays_on_layer_1():
    # the A..H line from step 15: A = (0, 0) ... H = (7, 0); C, F, H on layer 1, F on layer 2
    points = np.array([[x, 0] for x in range(8)], dtype=np.float32)
    lists = {(i, 0): [j for j in (i - 1, i + 1) if 0 <= j < 8] for i in range(8)}
    lists.update({(2, 1): [5], (5, 1): [2, 7], (7, 1): [5]})
    graph = graph_from(lists, levels=[0, 0, 1, 0, 0, 2, 0, 1], m=2)

    distances = CountingDistances(points, [0.4, 0])
    ids, _ = search_layer(graph, distances, [graph.entry_point], 1, 1)
    assert ids.tolist() == [2]  # C: the nearest node that lives on layer 1
    assert set(distances.scored) <= {2, 5, 7}

    ids, _ = search_layer(graph, CountingDistances(points, [0.4, 0]), ids, 1, 0)
    assert ids.tolist() == [0]  # then layer 0 walks C -> B -> A


def test_several_and_repeated_entry_points():
    distances = CountingDistances(POINTS, [0, 0])
    ids, _ = search_layer(graph_from(LINKS), distances, [T, T, E, T], 2, 0)
    assert ids.tolist() == [N, T]
    assert len(distances.scored) == len(set(distances.scored))


def test_more_entry_points_than_ef_keeps_the_best():
    ids, dists = search_layer(graph_from({}, levels=[0] * 6), CountingDistances(POINTS, [0, 0]),
                              range(6), 2, 0)  # fmt: skip
    assert ids.tolist() == [N, T]  # no links at all: only the entry points can be returned
    assert dists.tolist() == [2, 8]


def test_numpy_integer_arguments_are_accepted():
    ids, _ = search_layer(graph_from(LINKS), CountingDistances(POINTS, [0, 0]),
                          np.int32(E), np.int64(2), np.int64(0))  # fmt: skip
    assert ids.tolist() == [N, T]


# --- errors ----------------------------------------------------------------------------


@pytest.mark.parametrize("ef", [0, -1, 2.0, True, None])
def test_bad_ef_is_refused(ef):
    with pytest.raises(ValueError, match="ef must be"):
        search_layer(graph_from(LINKS), CountingDistances(POINTS, [0, 0]), [E], ef, 0)


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ([], "non-empty list of node ids"),
        ([[E]], "non-empty list of node ids"),
        ([1.0], "non-empty list of node ids"),
        ([True], "non-empty list of node ids"),
        ([6], r"entry points must be nodes 0..5"),
        ([-1], r"entry points must be nodes 0..5"),
    ],
)
def test_bad_entry_points_are_refused(entry, match):
    with pytest.raises(ValueError, match=match):
        search_layer(graph_from(LINKS), CountingDistances(POINTS, [0, 0]), entry, 2, 0)


def test_entry_point_must_live_on_the_layer():
    graph = graph_from({}, levels=[1, 0])
    with pytest.raises(ValueError, match="entry point 1 does not live on layer 1"):
        search_layer(graph, CountingDistances(POINTS[:2], [0, 0]), [0, 1], 1, 1)
    with pytest.raises(ValueError, match="layer must be"):
        search_layer(graph, CountingDistances(POINTS[:2], [0, 0]), [0], 1, -1)


def test_distance_function_must_return_one_value_per_id():
    def as_a_row(ids):  # what store_distances returns: shape (1, n), not (n,)
        return ((POINTS[ids] ** 2).sum(axis=1))[None, :]

    with pytest.raises(ValueError, match=r"one value per id \(1\), got shape \(1, 1\)"):
        search_layer(graph_from(LINKS), as_a_row, [E], 2, 0)


# --- choosing links: the lesson's example and the rule's edge cases -----------------------

# q = (0, 0); a = (2, 0), b = (2, 1), c = (3, 0) to the east, w = (-3, 1) to the west
CANDIDATES = np.array([[2, 0], [2, 1], [3, 0], [-3, 1]], dtype=np.float32)


def sq_dists(points, origin):
    return ((np.asarray(points, dtype=np.float32) - np.float32(origin)) ** 2).sum(axis=-1)


def pairwise(points):
    points = np.asarray(points, dtype=np.float32)
    return ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)


def test_heuristic_keeps_one_link_per_direction_in_the_lesson_example():
    dists = sq_dists(CANDIDATES, [0, 0])
    assert dists.tolist() == [4, 5, 9, 10]
    assert select_heuristic(dists, pairwise(CANDIDATES), 2).tolist() == [0, 3]  # a and w
    assert select_simple(dists, 2).tolist() == [0, 1]  # a and b: both east
    # with M = 3 the heuristic still keeps two: b and c are behind a
    assert select_heuristic(dists, pairwise(CANDIDATES), 3).tolist() == [0, 3]
    assert select_simple(dists, 3).tolist() == [0, 1, 2]


def test_heuristic_on_a_line_keeps_only_the_first():
    points = np.array([[1, 0], [2, 0], [3, 0]], dtype=np.float32)  # all on one side of q
    assert select_heuristic(sq_dists(points, [0, 0]), pairwise(points), 3).tolist() == [0]


def test_heuristic_keeps_a_candidate_on_the_boundary():
    # e = (1, 1), kept r = (1, 0): d(e, q) = 2 but d(e, r) = 1, so r is closer: rejected.
    # Made exactly as close as q (d(e, r) = 2), e is kept: the rule rejects only if closer.
    points = np.array([[1, 0], [1, 1]], dtype=np.float32)
    dists = sq_dists(points, [0, 0])
    pair = pairwise(points)
    assert pair[1, 0] < dists[1]  # here r is closer to e than q is: rejected
    assert select_heuristic(dists, pair, 2).tolist() == [0]
    pair[1, 0] = pair[0, 1] = dists[1]  # exactly as close: kept
    assert select_heuristic(dists, pair, 2).tolist() == [0, 1]


def test_selection_with_fewer_candidates_than_m_and_none():
    dists = sq_dists(CANDIDATES[:1], [0, 0])
    assert select_heuristic(dists, pairwise(CANDIDATES[:1]), 5).tolist() == [0]
    assert select_simple(dists, 5).tolist() == [0]
    empty = np.empty(0, dtype=np.float32)
    assert select_heuristic(empty, np.empty((0, 0)), 3).size == 0
    assert select_simple(empty, 3).size == 0


# --- HNSWIndex: the Check (reachability by BFS, list limits) and recall ---------------------

CHECK_DATA = make_clustered(1_000, 32, n_queries=200, seed=0)  # 100 clusters of ~10 vectors


@pytest.fixture(scope="module")
def built():
    index = HNSWIndex(CHECK_DATA.dim)
    index.build(np.arange(CHECK_DATA.n), CHECK_DATA.vectors)
    return index


@pytest.fixture(scope="module")
def flat_ids():
    flat = FlatIndex(CHECK_DATA.dim)
    flat.build(np.arange(CHECK_DATA.n), CHECK_DATA.vectors)
    return flat, flat.search_batch(CHECK_DATA.queries, 10)[0]


def recall(found, true):
    return np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, true, strict=True)])


def test_check_every_node_is_reachable_from_the_entry_point_on_every_layer(built):
    # A regression check on this data, not a guarantee: on random 10K vectors the heuristic
    # leaves 43 nodes unreachable (DESIGN.md, step 17; EXPERIMENTS.md, E6).
    graph = built.graph
    for layer in range(graph.max_level + 1):
        on_layer = graph.nodes_on(layer)
        reached = graph.reachable(layer)
        missed = np.setdiff1d(on_layer, reached)
        assert missed.size == 0, f"layer {layer}: {missed.size} of {on_layer.size} unreachable"


def test_check_no_list_is_over_its_limit(built):
    graph = built.graph
    for layer in range(graph.max_level + 1):
        assert graph.degrees(layer).max() <= graph.max_degree(layer)
    assert graph.degrees(0).max() > built.m  # lists do grow past M through links back


def test_recall_against_brute_force(built, flat_ids):
    _, true = flat_ids
    found, _ = built.search_batch(CHECK_DATA.queries, 10, ef_search=100)
    assert recall(found, true) >= 0.95


def test_ef_search_of_n_gives_exactly_flat_results(built, flat_ids):
    # with ef >= N nothing is ever dropped from W, so every reachable node is visited
    flat, _ = flat_ids
    queries = CHECK_DATA.queries[:20]
    ids, dists = built.search_batch(queries, 10, ef_search=CHECK_DATA.n)
    flat_ids_, flat_dists = flat.search_batch(queries, 10)
    assert np.array_equal(ids, flat_ids_)
    np.testing.assert_allclose(dists, flat_dists, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("selection", "m"), [("heuristic", 2), ("simple", 4)])
def test_ef_search_of_n_is_exact_among_the_reachable_vectors(selection, m):
    # Too few links leave some nodes unreachable. The largest ef_search cannot find those, but
    # it must find everything else: any other miss would be a bug in the search.
    ds = make_clustered(400, 8, n_clusters=10, n_queries=50, seed=0)
    index = HNSWIndex(8, m=m, ef_construction=10, selection=selection, seed=0)
    index.build(np.arange(ds.n), ds.vectors)
    graph, lost = index.graph, 0
    for query in ds.queries:
        start = np.array([graph.entry_point])  # the walk down to layer 0, as in _search_rows
        for layer in range(graph.max_level, 0, -1):
            start = search_layer(graph, index._distances_to(query), start, 1, layer)[0]
        reachable = graph.reachable(0, start=int(start[0]))
        expected = exact_top(ds.vectors, query, reachable, 10)[0]
        assert index.search(query, 10, ef_search=ds.n)[0].tolist() == expected
        lost += len(set(exact_top(ds.vectors, query, np.arange(ds.n), 10)[0]) - set(expected))
    assert lost > 0  # otherwise this test says nothing about unreachable vectors


def test_levels_come_from_the_seeded_generator(built):
    expected = draw_levels(np.random.default_rng(0), CHECK_DATA.n, level_multiplier(16))
    assert built.graph.levels.tolist() == expected.tolist()


def test_memory_is_store_plus_graph_plus_the_marks_of_compiled_code(built):
    marks = 4 * built.graph.capacity if built.compiled else 0
    assert built.nbytes == built._store.nbytes + built.graph.nbytes + marks


# --- links in both directions, and shrinking --------------------------------------------


@pytest.mark.parametrize("selection", ["heuristic", "simple"])
def test_links_go_both_ways_while_no_list_overflows(selection):
    # 17 nodes at M = 16: no list can pass 2M on layer 0 or M above, so nothing is cut
    rng = np.random.default_rng(1)
    index = HNSWIndex(8, m=16, ef_construction=16, selection=selection)
    index.build(np.arange(17), rng.normal(size=(17, 8)).astype(np.float32))
    graph = index.graph
    for layer in range(graph.max_level + 1):
        for node in graph.nodes_on(layer).tolist():
            for nb in graph.neighbors(node, layer).tolist():
                assert node in graph.neighbors(nb, layer).tolist(), (layer, node, nb)


@pytest.mark.parametrize("selection", ["heuristic", "simple"])
def test_shrinking_keeps_every_list_within_its_limit(selection):
    rng = np.random.default_rng(2)
    index = HNSWIndex(8, m=2, ef_construction=10, selection=selection)
    index.build(np.arange(300), rng.normal(size=(300, 8)).astype(np.float32))
    graph = index.graph
    for layer in range(graph.max_level + 1):
        assert graph.degrees(layer).max() <= graph.max_degree(layer)
    assert graph.degrees(0).max() == 4  # some layer-0 lists reached 2M and were cut back


def test_heuristic_lists_are_no_longer_than_simple_ones():
    ds = make_clustered(500, 16, n_clusters=10, n_queries=0, seed=3)
    degree = {}
    for selection in ("heuristic", "simple"):
        index = HNSWIndex(16, m=8, ef_construction=32, selection=selection)
        index.build(np.arange(ds.n), ds.vectors)
        degree[selection] = index.graph.degrees(0).mean()
    assert degree["heuristic"] < degree["simple"]


# --- behaviour --------------------------------------------------------------------------


def small_data(n=200, dim=8, seed=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim)).astype(np.float32), rng.normal(size=(20, dim)).astype(
        np.float32
    )


def test_same_seed_same_graph_and_results():
    vectors, queries = small_data()
    a, b = HNSWIndex(8, m=4, ef_construction=20), HNSWIndex(8, m=4, ef_construction=20)
    a.build(np.arange(200), vectors)
    b.build(np.arange(200), vectors)
    assert a.graph.levels.tolist() == b.graph.levels.tolist()
    for layer in range(a.graph.max_level + 1):
        for node in a.graph.nodes_on(layer).tolist():
            assert a.graph.neighbors(node, layer).tolist() == b.graph.neighbors(node, layer).tolist()
    assert np.array_equal(a.search_batch(queries, 5)[0], b.search_batch(queries, 5)[0])

    c = HNSWIndex(8, m=4, ef_construction=20, seed=1)
    c.build(np.arange(200), vectors)
    assert c.graph.levels.tolist() != a.graph.levels.tolist()


def test_rebuilding_gives_the_same_graph_again():
    vectors, queries = small_data()
    index = HNSWIndex(8, m=4, ef_construction=20)
    index.build(np.arange(200), vectors)
    first = index.search_batch(queries, 5)[0]
    index.build(np.arange(200), vectors)  # the generator restarts from the seed
    assert np.array_equal(index.search_batch(queries, 5)[0], first)


def test_add_after_build_uses_the_users_ids():
    vectors, queries = small_data(n=400)
    ids = 1_000 + 7 * np.arange(400)
    index = HNSWIndex(8, m=8, ef_construction=40)
    index.build(ids[:200], vectors[:200])
    index.add(ids[200:], vectors[200:])
    assert len(index) == 400 and len(index.graph) == 400
    flat = FlatIndex(8)
    flat.build(ids, vectors)
    found, _ = index.search_batch(queries, 10, ef_search=80)
    assert set(found.ravel().tolist()) <= set(ids.tolist())
    assert recall(found, flat.search_batch(queries, 10)[0]) >= 0.95


def test_add_into_an_empty_index_works_without_build():
    vectors, queries = small_data(n=50)
    index = HNSWIndex(8, m=4, ef_construction=20)
    index.add(np.arange(50), vectors)
    ids, _ = index.search_batch(queries, 3, ef_search=50)
    assert (ids >= 0).all()


def test_cosine_metric_against_brute_force():
    ds = make_clustered(600, 16, n_clusters=12, n_queries=50, metric="cosine", seed=5)
    index = HNSWIndex(16, metric="cosine", m=8, ef_construction=40)
    index.build(np.arange(ds.n), ds.vectors)
    flat = FlatIndex(16, metric="cosine")
    flat.build(np.arange(ds.n), ds.vectors)
    found, dists = index.search_batch(ds.queries, 10, ef_search=80)
    assert recall(found, flat.search_batch(ds.queries, 10)[0]) >= 0.95
    assert ((dists >= 0) & (dists <= 2)).all()  # 1 - cosine


def test_random_data_against_brute_force():
    ds = make_random(800, 16, n_queries=50, seed=6)
    index = HNSWIndex(16, m=8, ef_construction=40)
    index.build(np.arange(ds.n), ds.vectors)
    flat = FlatIndex(16)
    flat.build(np.arange(ds.n), ds.vectors)
    found, _ = index.search_batch(ds.queries, 10, ef_search=100)
    assert recall(found, flat.search_batch(ds.queries, 10)[0]) >= 0.9


def test_empty_and_tiny_indexes():
    index = HNSWIndex(4)
    ids, dists = index.search_batch(np.zeros((2, 4)), 3)
    assert (ids == -1).all() and np.isinf(dists).all()
    index.build([], np.zeros((0, 4)))
    assert len(index) == 0 and index.search(np.zeros(4), 2)[0].tolist() == [-1, -1]

    index.build([42], [[1, 0, 0, 0]])
    ids, dists = index.search([0, 0, 0, 0], 3)
    assert ids.tolist() == [42, -1, -1]
    assert dists[0] == pytest.approx(1) and np.isinf(dists[1:]).all()
    assert index.search_batch(np.zeros((2, 4)), 0)[0].shape == (2, 0)


def test_k_above_n_is_padded():
    vectors, queries = small_data(n=5)
    index = HNSWIndex(8, m=4, ef_construction=8)
    index.build(np.arange(5), vectors)
    ids, dists = index.search_batch(queries, 8)
    assert (ids[:, :5] >= 0).all() and (ids[:, 5:] == -1).all() and np.isinf(dists[:, 5:]).all()
    assert sorted(ids[0, :5].tolist()) == [0, 1, 2, 3, 4]


def test_ef_search_can_be_changed_and_passed_per_call():
    vectors, queries = small_data()
    index = HNSWIndex(8, m=4, ef_construction=20, ef_search=10)
    index.build(np.arange(200), vectors)
    per_call = index.search_batch(queries, 5, ef_search=200)[0]
    index.ef_search = 200
    assert index.ef_search == 200
    assert np.array_equal(index.search_batch(queries, 5)[0], per_call)


def test_invalid_build_keeps_the_old_index():
    vectors, queries = small_data()
    index = HNSWIndex(8, m=4, ef_construction=20)
    index.build(np.arange(200), vectors)
    before = index.search_batch(queries, 5)[0]
    with pytest.raises(ValueError):
        index.build([0, 0], vectors[:2])  # repeated id
    assert len(index) == 200
    assert np.array_equal(index.search_batch(queries, 5)[0], before)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"m": 1}, "M must be"),
        ({"m": 16, "ef_construction": 15}, "ef_construction must be an integer >= 16"),
        ({"ef_search": 0}, "ef_search must be"),
        ({"selection": "nearest"}, "selection must be one of"),
        ({"metric": "manhattan"}, "metric"),
    ],
)
def test_bad_parameters_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        HNSWIndex(4, **kwargs)


def test_bad_search_arguments_are_refused():
    index = HNSWIndex(4)
    index.build([0, 1], np.eye(2, 4))
    with pytest.raises(ValueError, match="use search_batch"):
        index.search(np.zeros((1, 4)), 1)
    with pytest.raises(ValueError, match=r"shape \(Q, 4\)"):
        index.search_batch(np.zeros((1, 3)), 1)
    with pytest.raises(ValueError, match="k must be"):
        index.search_batch(np.zeros((1, 4)), -1)
    with pytest.raises(ValueError, match="ef_search must be"):
        index.search_batch(np.zeros((1, 4)), 1, ef_search=0)
    with pytest.raises(ValueError, match="ef_search must be"):
        index.ef_search = 0


def test_delete_save_and_load_come_later(tmp_path):
    index = HNSWIndex(4)
    with pytest.raises(NotImplementedError):
        index.delete([0])
    with pytest.raises(NotImplementedError):
        index.save(tmp_path)
    with pytest.raises(NotImplementedError):
        HNSWIndex.load(tmp_path)


# --- the pieces of an insertion, tested directly -------------------------------------------


@pytest.mark.parametrize(("selection", "kept"), [("simple", [5, 1, 2, 3]), ("heuristic", [5, 1])])
def test_an_overflowing_list_is_cut_back_by_the_rule_seen_from_that_node(selection, kept):
    # node 0 at the origin, nodes 1-4 at x = 1..4, node 5 at (0, 0.5): the nearest of all
    points = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [0, 0.5]], dtype=np.float32)
    index = HNSWIndex(2, m=2, ef_construction=2, selection=selection)  # layer 0 holds 2M = 4
    index.build(np.arange(6), points)
    index.graph.set_neighbors(0, 0, [1, 2, 3, 4])  # full
    index._link_back(0, 5, 0)  # one more: 5 links, over the limit
    # simple keeps the 4 nearest to node 0; the heuristic keeps 5, then 1 (d(1, 5) = 1.25 >=
    # d(1, 0) = 1), and drops 2, 3, 4, which are closer to 1 than to node 0
    assert index.graph.neighbors(0, 0).tolist() == kept


def test_each_layer_down_starts_from_all_candidates_of_the_layer_above(monkeypatch):
    calls = []
    real = hnsw_module.search_layer

    def recording(graph, distances, entry_points, ef, layer, **kwargs):
        ids, dists = real(graph, distances, entry_points, ef, layer, **kwargs)
        calls.append((layer, ef, sorted(np.asarray(entry_points).tolist()), ids.tolist()))
        return ids, dists

    vectors, _ = small_data(n=200)
    index = HNSWIndex(8, m=4, ef_construction=20, compiled=False)  # the spy needs Python code
    index.build(np.arange(199), vectors[:199])
    top = index.graph.max_level
    index._rng = FixedLevel(top)  # the next node gets the top level: searched on every layer
    monkeypatch.setattr(hnsw_module, "search_layer", recording)
    index.add([199], vectors[199:])

    assert [layer for layer, *_ in calls] == list(range(top, -1, -1))
    assert all(ef == 20 for _, ef, _, _ in calls)
    for (_, _, _, found_above), (_, _, entry_below, _) in itertools.pairwise(calls):
        assert entry_below == sorted(found_above)


class FixedLevel:
    """Stands in for the index's generator so the next drawn level is exactly `level`."""

    def __init__(self, level):
        self.level = level

    def random(self, n):
        # draw_levels computes floor(-ln(1 - r) x mL); pick r so that it lands inside `level`
        m_l = level_multiplier(4)
        return np.full(n, 1 - np.exp(-(self.level + 0.5) / m_l))


def test_k_above_ef_search_still_returns_k_results():
    vectors, queries = small_data()
    index = HNSWIndex(8, m=4, ef_construction=20)
    index.build(np.arange(200), vectors)
    ids, _ = index.search_batch(queries, 10, ef_search=1)  # ef is raised to k
    assert (ids >= 0).all()
