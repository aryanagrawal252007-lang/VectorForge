"""HNSW's inner loops, compiled to machine code with Numba.

Why: a graph walk scores about six new vectors at a time, because it has to see their distances
before it knows which node to expand next. In Python, starting each of those small NumPy calls
costs far more than the arithmetic inside it. Compiled, the same loop has almost no fixed cost.

These are the same algorithms as in hnsw.py, which stays the readable reference: the same
comparisons on (distance, node), the same insertion order, the same links. The tests build both
versions and compare them. Three things differ:
  - the walk keeps one sorted array where search_layer has two heaps (see walk_layer);
  - pick_links skips the distances that the heuristic never looks at;
  - the last digit of a distance, because its products are added in another order.

Numba is used only as a compiler: it turns the functions below into machine code the first
time they are called and keeps the result in __pycache__ for the next run. Compiled code works
on arrays and numbers, not on Python objects, so vectors, graph and marks arrive as tuples of
arrays. Nothing here checks its input; HNSWIndex does that before calling.

No list comprehensions in compiled functions: with Numba 0.68 on Python 3.14, one in _link_back
made the compiler silently drop the function's writes to the graph (DESIGN.md, step 19).
"""

import heapq
from typing import NamedTuple

import numpy as np
from numba import njit

from vectorforge.indexes.hnsw_graph import GraphArrays

L2, COSINE, DOT = 0, 1, 2  # the metric as a number: comparing strings in a hot loop is slow
METRIC_CODES = {"l2": L2, "cosine": COSINE, "dot": DOT}


class Space(NamedTuple):
    """The stored vectors and how to compare them."""

    X: np.ndarray  # (N, D) float32, unit length for cosine
    sq_norms: np.ndarray  # (N,) float32, ||x||^2
    metric: int  # L2, COSINE or DOT


class Seen(NamedTuple):
    """Which nodes the current walk has visited, without clearing anything between walks.

    Every walk gets a new number. marks[node] is the number of the last walk that saw the node,
    so "visited" means marks[node] == this walk's number, and starting a walk costs O(1)
    instead of O(N). 4 bytes per node.

    Two walks must not share one Seen at the same time. Example: walk 7 marks node A. Walk 8 then
    marks A too. Walk 7 gets to A by another link, sees an 8, takes A for new and may return it
    twice. So every thread borrows its own (HNSWIndex._borrow_marks).
    """

    marks: np.ndarray  # (capacity,) int32
    walk: np.ndarray  # (1,) int64: the current walk's number, in an array so it can be changed


def new_seen(capacity: int) -> Seen:
    return Seen(np.zeros(capacity, dtype=np.int32), np.zeros(1, dtype=np.int64))


@njit(cache=True)
def _next_walk(seen: Seen) -> int:
    """A number no mark holds yet. When int32 runs out, wipe the marks and start again at 1."""
    if seen.walk[0] == 2**31 - 1:
        seen.marks[:] = 0
        seen.walk[0] = 0
    seen.walk[0] += 1
    return seen.walk[0]


@njit(cache=True, fastmath={"reassoc", "nsz", "contract"})
def _dot(a: np.ndarray, b: np.ndarray) -> np.float32:
    """a . b in float32, O(D).

    `reassoc` lets the compiler add the products in another order. Without it, it must add them
    one after the other, because float addition is not associative: (a + b) + c can differ from
    a + (b + c) in the last digit. With it, SIMD instructions add several at once.
    `contract` allows multiply-and-add in one instruction, and `nsz` ignores the sign of zero.
    The other fastmath flags stay off: they assume there is never an inf or a NaN.
    """
    total = np.float32(0)
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    return total


@njit(cache=True)
def distance_to(query: np.ndarray, q_sq: float, space: Space, row: int) -> np.float32:
    """Distance from the query to one stored vector, smaller = more similar. O(D).

    The same formulas as flat.store_distances. The query is unit length for cosine;
    q_sq = ||query||^2 is used by L2 only.
    """
    dot = _dot(query, space.X[row])
    if space.metric == L2:
        return np.float32(max(q_sq - 2 * dot + space.sq_norms[row], 0.0))
    if space.metric == COSINE:
        return np.float32(1 - min(max(dot, -1.0), 1.0))
    return np.float32(-dot)


@njit(cache=True)
def _slot(graph: GraphArrays, node: int, layer: int) -> tuple[np.ndarray, np.ndarray, int]:
    """(links, counts, row) that hold node's list on `layer`, as in LayeredGraph._slot."""
    if layer == 0:
        return graph.links0, graph.count0, node
    return graph.upper, graph.upper_count, graph.upper_start[node] + layer - 1


@njit(cache=True)
def _place(
    nodes: np.ndarray, dists: np.ndarray, expanded: np.ndarray, n: int, node: int, d: np.float32
) -> tuple[int, int]:
    """Put a scored node into the sorted arrays, which hold n nodes; return (its place, new n).

    An insertion sort step: slide everything farther one place to the right. When the arrays
    are full the farthest node falls off the end; a node farther than that is not admitted, and
    its place is n. O(n) moves of 13 bytes each, about n / 2 on average.
    """
    full = n == len(nodes)
    if full and not (d, node) < (dists[n - 1], nodes[n - 1]):
        return n, n
    i = n - 1 if full else n
    while i > 0 and (d, node) < (dists[i - 1], nodes[i - 1]):
        nodes[i], dists[i], expanded[i] = nodes[i - 1], dists[i - 1], expanded[i - 1]
        i -= 1
    nodes[i], dists[i], expanded[i] = node, d, False
    return i, n if full else n + 1


@njit(cache=True)
def walk_layer(
    query: np.ndarray, q_sq: float, space: Space, graph: GraphArrays, seen: Seen,
    entry: np.ndarray, ef: int, layer: int,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """hnsw.search_layer, compiled: the ef nearest nodes a best-first walk finds, nearest first.

    One sorted array replaces search_layer's two heaps. It holds the best ef nodes so far,
    nearest first, each marked as expanded or not. Each turn expands the nearest node not yet
    expanded; the walk ends when there is none. It makes the same choices as the heaps: a
    candidate that is no longer among the best ef is farther than the worst of them, and
    search_layer stops when it meets such a candidate, so it never expands one either.

    O(v x D) for v visited nodes, plus O(ef) to place each admitted node. A heap needs only
    O(log ef), but up to ef = 400 at least, sliding a few numbers along costs less than the
    heap's bookkeeping (EXPERIMENTS.md, E8).
    """
    walk = _next_walk(seen)
    room = min(ef, len(seen.marks))  # there are never more results than nodes
    nodes, dists = np.empty(room, dtype=np.int64), np.empty(room, dtype=np.float32)
    expanded, n = np.zeros(room, dtype=np.bool_), 0

    for e in entry:
        if seen.marks[e] != walk:  # skips repeated entry points
            seen.marks[e] = walk
            _, n = _place(nodes, dists, expanded, n, e, distance_to(query, q_sq, space, e))

    i = 0  # everything before i is expanded
    while i < n:
        if expanded[i]:
            i += 1
            continue
        expanded[i] = True
        nearest_new = i + 1
        links, counts, row = _slot(graph, nodes[i], layer)
        for j in range(counts[row]):
            e = links[row, j]
            if seen.marks[e] != walk:
                seen.marks[e] = walk
                d = distance_to(query, q_sq, space, e)
                place, n = _place(nodes, dists, expanded, n, e, d)
                nearest_new = min(nearest_new, place)
        i = nearest_new  # go back if a neighbour landed before i
    return nodes[:n], dists[:n]


@njit(cache=True)
def walk_filtered(
    query: np.ndarray, q_sq: float, space: Space, graph: GraphArrays, seen: Seen,
    entry: int, ef: int, allowed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """hnsw.search_layer with `allowed`, compiled: on layer 0, from one entry point.

    The results are a sorted array as in walk_layer. The nodes to expand need a structure of
    their own here, since most of them are no results. There can be thousands, so it is a heap.
    """
    walk = _next_walk(seen)
    nodes, dists = np.empty(ef, dtype=np.int64), np.empty(ef, dtype=np.float32)
    unused, n = np.zeros(ef, dtype=np.bool_), 0  # _place wants marks for expanded nodes
    seen.marks[entry] = walk
    d = distance_to(query, q_sq, space, entry)
    if allowed[entry]:
        _, n = _place(nodes, dists, unused, n, entry, d)
    heap = [(d, np.int64(entry))]
    while len(heap):
        d, c = heapq.heappop(heap)
        if n == ef and (d, c) > (dists[n - 1], nodes[n - 1]):
            break
        links, counts, row = _slot(graph, c, 0)
        for j in range(counts[row]):
            e = np.int64(links[row, j])
            if seen.marks[e] == walk:
                continue
            seen.marks[e] = walk
            d = distance_to(query, q_sq, space, e)
            if n == ef and (d, e) > (dists[n - 1], nodes[n - 1]):
                continue
            heapq.heappush(heap, (d, e))
            if allowed[e]:
                _, n = _place(nodes, dists, unused, n, e, d)
    return nodes[:n], dists[:n]


# --- building ----------------------------------------------------------------------------


@njit(cache=True)
def pick_links(
    space: Space, cand: np.ndarray, cand_d: np.ndarray, m: int, heuristic: bool
) -> np.ndarray:
    """The candidates to link to (node ids), from a list sorted nearest first.

    The rules of select_heuristic and select_simple. select_heuristic is given the distances
    between all C candidates, C^2 of them; here each is computed when the rule asks for it,
    and the first link that is too close settles the matter. At most C x m, usually far fewer.
    """
    kept = np.empty(min(m, len(cand)), dtype=np.int64)
    n = 0
    for i in range(len(cand)):
        if n == len(kept):
            break
        if heuristic and not _far_from_all(space, cand[i], cand_d[i], kept[:n]):
            continue
        kept[n] = cand[i]
        n += 1
    return kept[:n]


@njit(cache=True)
def _far_from_all(space: Space, node: int, d: np.float32, kept: np.ndarray) -> bool:
    """Is `node` at least as far from every kept link as from the node choosing (d)?"""
    for r in kept:
        if not distance_to(space.X[node], space.sq_norms[node], space, r) >= d:
            return False
    return True


@njit(cache=True)
def _link_back(
    space: Space, graph: GraphArrays, e: int, node: int, layer: int, heuristic: bool
) -> None:
    """Add `node` to e's list; if the list is full, choose again from e's point of view."""
    links, counts, row = _slot(graph, e, layer)
    n, limit = counts[row], links.shape[1]  # the rows are exactly as wide as the limit
    if n < limit:
        links[row, n] = node
        counts[row] = n + 1
        return
    # Its limit + 1 candidates, sorted nearest first, ties to the lower node: an insertion sort,
    # which slides each new one left past everything that is farther. Fast for a few dozen items.
    cand, cand_d = np.empty(limit + 1, dtype=np.int64), np.empty(limit + 1, dtype=np.float32)
    for i in range(limit + 1):
        other = np.int64(links[row, i]) if i < limit else np.int64(node)
        d = distance_to(space.X[e], space.sq_norms[e], space, other)
        j = i
        while j > 0 and (d, other) < (cand_d[j - 1], cand[j - 1]):
            cand[j], cand_d[j] = cand[j - 1], cand_d[j - 1]
            j -= 1
        cand[j], cand_d[j] = other, d
    _set_links(graph, e, layer, pick_links(space, cand, cand_d, limit, heuristic))


@njit(cache=True)
def _set_links(graph: GraphArrays, node: int, layer: int, ids: np.ndarray) -> None:
    """LayeredGraph.set_neighbors without its checks. What it would check holds by design:
    the ids are distinct nodes that a walk on this layer found, and never the node itself."""
    links, counts, row = _slot(graph, node, layer)
    links[row, : len(ids)] = ids
    links[row, len(ids) :] = -1
    counts[row] = len(ids)


@njit(cache=True)
def insert_node(
    space: Space, graph: GraphArrays, seen: Seen,
    node: int, level: int, entry_point: int, top: int, m: int, ef_construction: int,
    heuristic: bool,
) -> None:  # fmt: skip
    """HNSWIndex._insert, compiled: link a stored vector into the graph on layers 0..level.

    The node already has its (empty) lists; entry_point and top are the graph's from before it
    was added. Greedy walks lead down to its level; then, on each of its layers, a wide walk
    finds candidates, m of them become its links, and each of those links back.
    """
    query, q_sq = space.X[node].copy(), np.float64(space.sq_norms[node])
    entry = np.array([entry_point], dtype=np.int64)
    for layer in range(top, level, -1):
        entry = walk_layer(query, q_sq, space, graph, seen, entry, 1, layer)[0]
    for layer in range(min(top, level), -1, -1):
        cand, cand_d = walk_layer(query, q_sq, space, graph, seen, entry, ef_construction, layer)
        chosen = pick_links(space, cand, cand_d, m, heuristic)
        _set_links(graph, node, layer, chosen)
        for e in chosen:
            _link_back(space, graph, e, node, layer, heuristic)
        entry = cand  # all candidates start the walk one layer down


# --- deleting ----------------------------------------------------------------------------


@njit(cache=True)
def unlink(
    space: Space, graph: GraphArrays, seen: Seen, dead: np.ndarray, heuristic: bool, link_back: bool
) -> None:
    """HNSWIndex._unlink, compiled: repair every list that has a link to a dead node.

    One pass over all lists finds and fills them. Only then do their nodes link back, because
    filling reads the lists of dead nodes, which nobody links back to, and the node's own list.
    The dead nodes keep their lists; LayeredGraph.remove_nodes drops them afterwards.
    """
    repaired, n = np.empty((len(dead) + len(graph.upper), 2), dtype=np.int64), 0  # node, layer
    for node in range(len(dead)):
        if dead[node]:
            continue
        for layer in range(graph.levels[node] + 1):
            links, counts, row = _slot(graph, node, layer)
            hit = False  # checked here, because most lists have none and a call costs more
            for i in range(counts[row]):
                hit |= dead[links[row, i]]
            if hit:
                _fill_gaps(space, graph, seen, node, layer, dead, heuristic)
                repaired[n, 0], repaired[n, 1] = node, layer
                n += 1
    if not link_back:
        return
    for j in range(n):
        node, layer = repaired[j, 0], repaired[j, 1]
        links, counts, row = _slot(graph, node, layer)
        for i in range(counts[row]):
            _link_if_free(graph, links[row, i], node, layer)


@njit(cache=True)
def _fill_gaps(
    space: Space, graph: GraphArrays, seen: Seen,
    node: int, layer: int, dead: np.ndarray, heuristic: bool,
) -> None:  # fmt: skip
    """HNSWIndex._fill_gaps, compiled, for a list with at least one link to a dead node."""
    links, counts, row = _slot(graph, node, layer)
    limit = links.shape[1]
    walk = _next_walk(seen)  # marks the nodes that are no candidates, or are one already
    seen.marks[node] = walk
    kept, n = np.empty(limit, dtype=np.int64), 0
    for i in range(counts[row]):
        e = links[row, i]
        seen.marks[e] = walk
        if not dead[e]:
            kept[n] = e
            n += 1
    cand, c = np.empty((counts[row] - n) * limit, dtype=np.int64), 0
    for i in range(counts[row]):
        if dead[links[row, i]]:
            others, other_counts, other_row = _slot(graph, links[row, i], layer)
            for j in range(other_counts[other_row]):
                e = others[other_row, j]
                if seen.marks[e] != walk and not dead[e]:
                    seen.marks[e] = walk
                    cand[c] = e
                    c += 1
    cand = np.sort(cand[:c])
    cand_d = np.empty(c, dtype=np.float32)
    for i in range(c):
        cand_d[i] = distance_to(space.X[node], space.sq_norms[node], space, cand[i])
    # Sorted by node before, and mergesort keeps that order among equal distances.
    for i in np.argsort(cand_d, kind="mergesort"):
        if n == limit:
            break
        if not heuristic or _far_from_all(space, cand[i], cand_d[i], kept[:n]):
            kept[n] = cand[i]
            n += 1
    _set_links(graph, node, layer, kept[:n])


@njit(cache=True)
def _link_if_free(graph: GraphArrays, e: int, node: int, layer: int) -> None:
    """Add `node` to e's list, unless it is there already or the list is full."""
    links, counts, row = _slot(graph, e, layer)
    n = counts[row]
    if n == links.shape[1]:
        return
    for i in range(n):
        if links[row, i] == node:
            return
    links[row, n] = node
    counts[row] = n + 1


# --- searching ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def search_rows(
    space: Space, graph: GraphArrays, seen: Seen,
    queries: np.ndarray, k: int, ef: int, entry_point: int, top: int, allowed: np.ndarray,
    rows: np.ndarray, dists: np.ndarray,
) -> None:  # fmt: skip
    """HNSWIndex._search_rows for every query, in one compiled call.

    Writes the k nearest into rows[i] and dists[i]; places it cannot fill keep what they held.
    queries must be unit length for cosine. `allowed` is empty for a search without a filter.

    nogil: gives Python's global lock back while it runs, so that searches on several threads
    really run at the same time. It is safe because the arguments are arrays: this reads vectors
    and graph, and writes only to `seen`, `rows` and `dists`, which no other thread may use.
    """
    for i in range(len(queries)):
        query = queries[i]
        q_sq = np.float64(_dot(query, query))
        entry = np.array([entry_point], dtype=np.int64)
        for layer in range(top, 0, -1):
            entry = walk_layer(query, q_sq, space, graph, seen, entry, 1, layer)[0]
        if len(allowed):
            found, d = walk_filtered(query, q_sq, space, graph, seen, entry[0], ef, allowed)
        else:
            found, d = walk_layer(query, q_sq, space, graph, seen, entry, ef, 0)
        n = min(k, len(found))
        rows[i, :n] = found[:n]
        dists[i, :n] = d[:n]
