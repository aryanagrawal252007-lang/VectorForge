"""HNSW search on a LayeredGraph.

search_layer is the one routine every HNSW operation uses: going down through the upper layers
(ef = 1), the final search on layer 0 (ef = ef_search) and, when a node is inserted, the search
for its neighbours (ef = ef_construction).
"""

import heapq
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.hnsw_graph import LayeredGraph, _check_int

Pair = tuple[float, int]  # (distance, node): the order every comparison in the search uses


class SearchStep(NamedTuple):
    """One turn of search_layer's loop, recorded when a `trace` list is passed."""

    node: int  # the candidate taken from the candidate heap
    stopped: bool  # it was farther than the worst result, so the search ended here
    candidates: list[Pair]  # still to expand, nearest first
    results: list[Pair]  # the best found so far, nearest first


def _score(distances: Callable[[np.ndarray], np.ndarray], ids: list[int]) -> list[float]:
    """distances(ids) as Python floats, which the heaps compare faster than NumPy scalars."""
    d = np.asarray(distances(np.asarray(ids, dtype=np.int64)))
    if d.shape != (len(ids),):
        raise ValueError(
            f"distances(ids) must return one value per id ({len(ids)}), got shape {d.shape}"
        )
    return d.tolist()


def _sorted_results(results: list[Pair]) -> list[Pair]:
    """The result heap, which stores (-distance, -node), as (distance, node), nearest first."""
    return sorted((-neg_d, -neg_node) for neg_d, neg_node in results)


def search_layer(
    graph: LayeredGraph,
    distances: Callable[[np.ndarray], np.ndarray],
    entry_points: ArrayLike,
    ef: int,
    layer: int,
    *,
    trace: list[SearchStep] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The ef nodes nearest to the query that a best-first walk on `layer` finds, nearest first.

    `distances(ids)` returns the distance from the query to each node id (smaller = more
    similar). The search holds no vectors and knows no metric: the index passes a function over
    its VectorStore, and tests can pass hand-made distances.

    Algorithm 2 of the HNSW paper (arXiv:1603.09320), with three structures:
      C, candidates   min-heap of (d, node): the nearest node not yet expanded is next
      W, results      max-heap of at most ef nodes, stored as (-d, -node): its top is the worst
                      of the best ef, needed to admit a new node and to decide when to stop
      visited         every node scored so far; each distance is computed once, and the walk
                      ends even though the graph has cycles
    Each turn takes the nearest candidate c. If c is farther than the worst result, stop:
    every other candidate is farther still, and a far node's neighbours are usually far too.
    That is a bet, not a proof (a long edge can lead somewhere close), so recall can be below
    1, and a larger ef bets less. Otherwise c is expanded: its unvisited neighbours are scored
    in one call, and each joins C and W if W has fewer than ef nodes or it beats the worst.
    With ef = 1 this is greedy search.

    Every comparison is on the pair (distance, node), so equal distances go to the lower
    node, as in FlatIndex: results never depend on the order of a neighbour list. The final W
    is exactly the ef nearest of the visited nodes.

    Repeated entry points are dropped; when there are more than ef, the best ef start W.
    Returns node ids (int64) and distances (float32), at most ef of each.

    Complexity (v nodes visited, D dimensions):
        time      O(v x D) for distances, one batched call per expanded node,
                  + O(v log v) for the heaps (W alone costs O(log ef) per change)
        memory    O(v) for the visited set and C, O(ef) for W
    """
    _check_int("ef", ef, 1)
    _check_int("layer", layer, 0)
    entry = np.atleast_1d(np.asarray(entry_points))
    if entry.ndim != 1 or entry.size == 0 or not np.issubdtype(entry.dtype, np.integer):
        raise ValueError("entry_points must be a non-empty list of node ids")
    entry = np.unique(entry)  # sorted, without repeats
    if entry[0] < 0 or entry[-1] >= len(graph):
        raise ValueError(f"entry points must be nodes 0..{len(graph) - 1}, got {entry.tolist()}")
    too_low = graph.levels[entry] < layer
    if too_low.any():
        raise ValueError(f"entry point {entry[too_low][0]} does not live on layer {layer}")

    entry_ids = entry.tolist()
    visited = set(entry_ids)
    candidates: list[Pair] = list(zip(_score(distances, entry_ids), entry_ids, strict=True))
    heapq.heapify(candidates)
    results = [(-d, -node) for d, node in heapq.nsmallest(ef, candidates)]
    heapq.heapify(results)

    while candidates:
        d_c, c = heapq.heappop(candidates)
        worst = (-results[0][0], -results[0][1])
        if (d_c, c) > worst:
            if trace is not None:
                trace.append(SearchStep(c, True, sorted(candidates), _sorted_results(results)))
            break
        new = [e for e in graph.neighbors(c, layer).tolist() if e not in visited]
        if new:
            visited.update(new)
            for d_e, e in zip(_score(distances, new), new, strict=True):
                if len(results) < ef:
                    heapq.heappush(candidates, (d_e, e))
                    heapq.heappush(results, (-d_e, -e))
                elif (d_e, e) < (-results[0][0], -results[0][1]):
                    heapq.heappush(candidates, (d_e, e))
                    heapq.heapreplace(results, (-d_e, -e))  # drop the worst, add e: one sift
        if trace is not None:
            trace.append(SearchStep(c, False, sorted(candidates), _sorted_results(results)))

    found = _sorted_results(results)
    ids = np.array([node for _, node in found], dtype=np.int64)
    dists = np.array([d for d, _ in found], dtype=np.float32)
    return ids, dists
