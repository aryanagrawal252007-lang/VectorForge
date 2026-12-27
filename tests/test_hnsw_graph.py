"""Tests for the HNSW graph storage and random levels: the lesson's examples, the Check
(layer sizes shrink ~xM per layer on 100K), and the structure's rules and edge cases."""

import math

import numpy as np
import pytest

from vectorforge.indexes.hnsw_graph import (
    EMPTY,
    LayeredGraph,
    draw_levels,
    level_multiplier,
)


class FixedRandom:
    """Stands in for a numpy Generator: random() returns chosen numbers, to hit exact cases."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def random(self, n):
        assert n == self.values.size
        return self.values


def within_binomial(count, n, p, sigmas=5):
    """True if `count` is a plausible Binomial(n, p) draw: within `sigmas` standard deviations."""
    return abs(count - n * p) <= sigmas * math.sqrt(n * p * (1 - p))


# --- level multiplier and level draws -----------------------------------------------------


@pytest.mark.parametrize("m", [2, 4, 16, 32, np.int64(8)])
def test_level_multiplier_is_one_over_ln_m(m):
    assert level_multiplier(m) == pytest.approx(1 / math.log(m))


@pytest.mark.parametrize("m", [1, 0, -3, 2.5, True, "16", None])
def test_level_multiplier_rejects_m_below_two_and_non_integers(m):
    with pytest.raises(ValueError, match="M must be an integer >= 2"):
        level_multiplier(m)


def test_worked_example_from_the_lesson():
    # M = 4, mL = 0.721: U = 0.50, 0.20, 0.05 give levels 0, 1, 2 (U = 1 - random())
    levels = draw_levels(FixedRandom([0.50, 0.80, 0.95]), 3, level_multiplier(4))
    assert levels.tolist() == [0, 1, 2]
    assert levels.dtype == np.int32


def test_extreme_draws_give_finite_levels():
    # random() = 0 gives U = 1 and level 0; the largest random() gives U = 2^-53, level 53 at M = 2
    largest = np.nextafter(1.0, 0.0)  # 1 - 2^-53
    levels = draw_levels(FixedRandom([0.0, largest]), 2, level_multiplier(2))
    assert levels[0] == 0
    assert 52 <= levels[1] <= 53


def test_levels_are_never_negative():
    levels = draw_levels(np.random.default_rng(0), 1_000_000, level_multiplier(2))
    assert levels.min() == 0
    assert levels.max() <= 53


def test_same_seed_same_levels():
    m_l = level_multiplier(16)
    a = draw_levels(np.random.default_rng(7), 10_000, m_l)
    b = draw_levels(np.random.default_rng(7), 10_000, m_l)
    c = draw_levels(np.random.default_rng(8), 10_000, m_l)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("m", [2, 4, 16])
def test_probability_of_reaching_level_l_is_m_to_the_minus_l(m):
    n = 1_000_000
    levels = draw_levels(np.random.default_rng(1), n, level_multiplier(m))
    for layer in range(1, 5):
        p = m**-layer
        if n * p < 10:
            break  # too few expected draws for a meaningful check
        assert within_binomial(np.count_nonzero(levels >= layer), n, p)


def test_draw_levels_rejects_bad_arguments():
    rng = np.random.default_rng(0)
    assert draw_levels(rng, 0, 1.0).shape == (0,)
    with pytest.raises(ValueError, match="n must be"):
        draw_levels(rng, -1, 1.0)
    for m_l in [0.0, -1.0, math.inf, math.nan]:
        with pytest.raises(ValueError, match="mL must be"):
            draw_levels(rng, 10, m_l)


# --- the Check: layer sizes shrink ~xM per layer on 100K ----------------------------------


def test_check_layer_sizes_shrink_by_m_per_layer_on_100k():
    n, m = 100_000, 16
    levels = draw_levels(np.random.default_rng(0), n, level_multiplier(m))
    graph = LayeredGraph(m)
    for level in levels:
        graph.add_node(level)
    sizes = graph.layer_sizes()

    assert sizes[0] == n
    for layer, size in enumerate(sizes):
        assert within_binomial(size, n, m**-layer), (layer, size, n / m**layer)
    for layer in range(len(sizes) - 1):
        if n / m ** (layer + 1) >= 100:  # ratios of small counts are too noisy to compare
            assert sizes[layer] / sizes[layer + 1] == pytest.approx(m, rel=0.15)
    assert 3 <= graph.max_level <= 6  # log_16(100,000) = 4.2
    assert graph.levels[graph.entry_point] == graph.max_level


# --- the 2-D example from the lesson: A..H on a line, levels C = 1, F = 2, H = 1 ---------


def lesson_graph():
    graph = LayeredGraph(m=2, capacity=2)
    for level in [0, 0, 1, 0, 0, 2, 0, 1]:  # A B C D E F G H
        graph.add_node(level)
    A, B, C, D, E, F, G, H = range(8)
    chain = [A, B, C, D, E, F, G, H]
    for i, node in enumerate(chain):
        graph.set_neighbors(node, 0, [x for x in chain[max(0, i - 1) : i + 2] if x != node])
    graph.set_neighbors(C, 1, [F])
    graph.set_neighbors(F, 1, [C, H])
    graph.set_neighbors(H, 1, [F])
    return graph


def test_lesson_graph_shape():
    graph = lesson_graph()
    assert len(graph) == 8
    assert graph.entry_point == 5  # F, the only node on layer 2
    assert graph.max_level == 2
    assert graph.layer_sizes().tolist() == [8, 3, 1]
    assert graph.neighbors(5, 1).tolist() == [2, 7]  # F's long links reach C and H
    assert graph.neighbors(2, 0).tolist() == [1, 3]  # C's short links: B and D
    assert graph.neighbors(5, 2).size == 0  # F is alone on layer 2


# --- adding nodes -------------------------------------------------------------------------


def test_empty_graph():
    graph = LayeredGraph(m=4)
    assert len(graph) == 0
    assert graph.entry_point == EMPTY
    assert graph.max_level == -1
    assert graph.layer_sizes().size == 0
    assert graph.levels.size == 0


def test_ids_count_up_and_lists_start_empty():
    graph = LayeredGraph(m=4)
    assert [graph.add_node(level) for level in [0, 2, 1]] == [0, 1, 2]
    assert graph.levels.tolist() == [0, 2, 1]
    for node, level in enumerate([0, 2, 1]):
        for layer in range(level + 1):
            assert graph.neighbors(node, layer).size == 0


def test_entry_point_follows_the_highest_level_and_keeps_the_older_node_on_a_tie():
    graph = LayeredGraph(m=4)
    entries = []
    for level in [0, 2, 1, 2, 3, 3]:
        graph.add_node(level)
        entries.append((graph.entry_point, graph.max_level))
    assert entries == [(0, 0), (1, 2), (1, 2), (1, 2), (4, 3), (4, 3)]


@pytest.mark.parametrize("level", [-1, 1.0, True, None])
def test_add_node_rejects_bad_levels(level):
    with pytest.raises(ValueError, match="level must be"):
        LayeredGraph(m=4).add_node(level)


@pytest.mark.parametrize("kwargs", [{"m": 1}, {"m": 4, "capacity": 0}, {"m": 4, "capacity": 2.0}])
def test_constructor_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        LayeredGraph(**kwargs)


def test_growing_past_capacity_keeps_every_list():
    m = 3
    rng = np.random.default_rng(5)
    levels = draw_levels(rng, 300, level_multiplier(m))
    graph = LayeredGraph(m, capacity=1)  # starts with 1 node slot and 0 upper rows
    for level in levels:
        graph.add_node(level)

    expected = {}
    for node, level in enumerate(levels):
        for layer in range(level + 1):
            on_layer = np.flatnonzero(levels >= layer)
            on_layer = on_layer[on_layer != node]
            ids = rng.permutation(on_layer)[: rng.integers(0, graph.max_degree(layer) + 1)]
            graph.set_neighbors(node, layer, ids)
            expected[node, layer] = ids.tolist()
    for _ in range(300):  # more growth after the lists were set
        graph.add_node(int(rng.integers(0, 3)))

    for (node, layer), ids in expected.items():
        assert graph.neighbors(node, layer).tolist() == ids
    assert graph.levels[:300].tolist() == levels.tolist()


# --- neighbour lists ----------------------------------------------------------------------


def test_lists_are_separate_per_layer_and_per_node():
    graph = LayeredGraph(m=4)
    for level in [2, 2, 1, 0, 2]:
        graph.add_node(level)
    graph.set_neighbors(0, 0, [1, 2, 3])
    graph.set_neighbors(0, 1, [2])
    graph.set_neighbors(0, 2, [4, 1])
    graph.set_neighbors(1, 1, [0, 4])
    assert graph.neighbors(0, 0).tolist() == [1, 2, 3]
    assert graph.neighbors(0, 1).tolist() == [2]
    assert graph.neighbors(0, 2).tolist() == [4, 1]  # order kept as given
    assert graph.neighbors(1, 1).tolist() == [0, 4]
    assert graph.neighbors(1, 0).size == 0
    assert graph.neighbors(4, 2).size == 0


def test_set_neighbors_replaces_the_whole_list():
    graph = LayeredGraph(m=2)
    for _ in range(5):
        graph.add_node(0)
    graph.set_neighbors(0, 0, [1, 2, 3, 4])  # 2M = 4 on layer 0
    graph.set_neighbors(0, 0, np.array([3], dtype=np.int64))
    assert graph.neighbors(0, 0).tolist() == [3]
    graph.set_neighbors(0, 0, [])
    assert graph.neighbors(0, 0).size == 0
    assert graph._links0[0].tolist() == [EMPTY] * 4  # unused slots are reset, not left stale


def test_neighbors_is_a_read_only_view_and_set_neighbors_copies():
    graph = LayeredGraph(m=4)
    for _ in range(3):
        graph.add_node(0)
    ids = np.array([1, 2])
    graph.set_neighbors(0, 0, ids)
    ids[0] = 99  # the caller's array is not shared with the graph
    view = graph.neighbors(0, 0)
    assert view.tolist() == [1, 2]
    assert view.dtype == np.int32
    with pytest.raises(ValueError, match="read-only"):
        view[0] = 2
    with pytest.raises(ValueError, match="read-only"):
        graph.levels[0] = 5


def test_max_degree_is_2m_on_layer_0_and_m_above():
    graph = LayeredGraph(m=3)
    assert [graph.max_degree(layer) for layer in range(4)] == [6, 3, 3, 3]
    with pytest.raises(ValueError, match="layer must be"):
        graph.max_degree(-1)


def test_degree_limits_are_enforced():
    m = 3
    graph = LayeredGraph(m)
    for _ in range(10):
        graph.add_node(1)
    graph.set_neighbors(0, 0, range(1, 2 * m + 1))  # exactly 2M: allowed
    graph.set_neighbors(0, 1, range(1, m + 1))  # exactly M: allowed
    with pytest.raises(ValueError, match="at most 6 neighbours, got 7"):
        graph.set_neighbors(0, 0, range(1, 2 * m + 2))
    with pytest.raises(ValueError, match="at most 3 neighbours, got 4"):
        graph.set_neighbors(0, 1, range(1, m + 2))


@pytest.mark.parametrize(
    ("node", "layer", "ids", "error", "match"),
    [
        (3, 0, [1], IndexError, "node 3 is not in the graph"),
        (-1, 0, [1], IndexError, "node -1 is not in the graph"),
        (True, 0, [1], IndexError, "not in the graph"),
        (0, -1, [1], ValueError, "layer must be"),
        (1, 1, [0], ValueError, "node 1 lives on layers 0..0, not on layer 1"),
        (0, 0, [1, 3], ValueError, "must be nodes 0..2"),
        (0, 0, [-1], ValueError, "must be nodes 0..2"),
        (0, 0, [0, 1], ValueError, "cannot be its own neighbour"),
        (0, 0, [1, 1], ValueError, "must not repeat"),
        (0, 1, [1], ValueError, "node 1 does not live on layer 1"),
        (0, 0, [1.0], ValueError, "1-D array of integers"),
        (0, 0, [[1]], ValueError, "1-D array of integers"),
    ],
)
def test_set_neighbors_refuses_what_would_break_the_graph(node, layer, ids, error, match):
    graph = LayeredGraph(m=4)
    for level in [1, 0, 1]:
        graph.add_node(level)
    with pytest.raises(error, match=match):
        graph.set_neighbors(node, layer, ids)
    assert graph.neighbors(0, 0).size == 0  # a refused call changes nothing


def test_neighbors_checks_node_and_layer_too():
    graph = LayeredGraph(m=4)
    graph.add_node(0)
    with pytest.raises(IndexError):
        graph.neighbors(1, 0)
    with pytest.raises(ValueError, match="not on layer 1"):
        graph.neighbors(0, 1)


# --- sizes and memory ---------------------------------------------------------------------


def test_layer_sizes_count_every_layer_a_node_lives_on():
    graph = LayeredGraph(m=4)
    for level in [0, 2, 1, 0, 1]:
        graph.add_node(level)
    assert graph.layer_sizes().tolist() == [5, 3, 1]


def test_nbytes_formula():
    m, capacity = 4, 6
    graph = LayeredGraph(m, capacity)
    rows = capacity // (m - 1)
    assert graph.nbytes == capacity * (8 * m + 16) + rows * (4 * m + 4)  # 288 + 40
    assert graph.nbytes == 328


def test_memory_per_node_at_100k_and_m_16():
    n, m = 100_000, 16
    graph = LayeredGraph(m, capacity=n)
    for level in draw_levels(np.random.default_rng(0), n, level_multiplier(m)):
        graph.add_node(level)
    assert 140 <= graph.nbytes / n <= 155  # (8M + 16) = 144 B + ~4.5 B of upper rows


# --- nodes per layer, degrees and reachability (BFS) --------------------------------------


def test_nodes_on_and_degrees_follow_the_layers():
    graph = lesson_graph()
    assert graph.nodes_on(0).tolist() == list(range(8))
    assert graph.nodes_on(1).tolist() == [2, 5, 7]  # C, F, H
    assert graph.nodes_on(2).tolist() == [5]
    assert graph.degrees(0).tolist() == [1, 2, 2, 2, 2, 2, 2, 1]  # the ends of the line have 1
    assert graph.degrees(1).tolist() == [1, 2, 1]
    assert graph.degrees(2).tolist() == [0]
    assert graph.nodes_on(3).size == 0 and graph.degrees(3).size == 0


def test_reachable_walks_every_layer_from_the_entry_point():
    graph = lesson_graph()
    assert graph.reachable(0).tolist() == list(range(8))
    assert graph.reachable(1).tolist() == [2, 5, 7]
    assert graph.reachable(2).tolist() == [5]


def test_reachable_follows_links_one_way_only():
    graph = LayeredGraph(m=2)
    for _ in range(4):
        graph.add_node(0)
    graph.set_neighbors(0, 0, [1])
    graph.set_neighbors(1, 0, [2])  # 0 -> 1 -> 2, and nothing points back; 3 is alone
    assert graph.reachable(0, start=0).tolist() == [0, 1, 2]
    assert graph.reachable(0, start=2).tolist() == [2]
    assert graph.reachable(0, start=3).tolist() == [3]


def test_reachable_misses_a_disconnected_part():
    graph = LayeredGraph(m=2)
    for _ in range(5):
        graph.add_node(0)
    for a, b in [(0, 1), (1, 2), (3, 4)]:  # two islands: {0, 1, 2} and {3, 4}
        graph.set_neighbors(a, 0, [*graph.neighbors(a, 0).tolist(), b])
        graph.set_neighbors(b, 0, [*graph.neighbors(b, 0).tolist(), a])
    assert graph.reachable(0).tolist() == [0, 1, 2]  # entry point 0: the island {3, 4} is lost
    assert graph.reachable(0, start=4).tolist() == [3, 4]


def test_reachable_on_an_empty_graph_and_bad_starts():
    assert LayeredGraph(m=2).reachable(0).size == 0
    graph = lesson_graph()
    with pytest.raises(IndexError):
        graph.reachable(0, start=8)
    with pytest.raises(ValueError, match="not on layer 1"):
        graph.reachable(1, start=0)
