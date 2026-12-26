"""Tests for HNSW search_layer: the lesson's 6-node graph turn by turn (the Check), properties
on random graphs, and edge cases."""

import numpy as np
import pytest

from vectorforge.indexes.hnsw import SearchStep, search_layer
from vectorforge.indexes.hnsw_graph import LayeredGraph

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
