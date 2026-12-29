"""HNSWIndex: approximate search by walking a layered graph (arXiv:1603.09320).

search_layer is the one routine every HNSW operation uses: going down through the upper layers
(ef = 1), the final search on layer 0 (ef = ef_search) and, when a node is inserted, the search
for its neighbours (ef = ef_construction). select_simple and select_heuristic choose a node's
links from those candidates.

hnsw_fast.py holds the same routines compiled with Numba. HNSWIndex uses them when Numba is
installed; the Python versions here are the reference they are tested against.
"""

import heapq
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.indexes.base import CHUNK_QUERIES, MISSING_ID, Index
from vectorforge.indexes.flat import scan, store_distances
from vectorforge.indexes.hnsw_graph import (
    EMPTY,
    LayeredGraph,
    _check_int,
    draw_levels,
    level_multiplier,
)
from vectorforge.metrics import normalize
from vectorforge.persistence import load_folder, rebuilding, save_folder
from vectorforge.store import RowFilter, VectorStore, check_searchable
from vectorforge.threads import run_chunks

SELECTIONS = ("heuristic", "simple")

# Brute force replaces the filtered walk when m^2 <= this x ef x N, with m of N vectors passing.
# A walk has to look at ~ef x N / m nodes to meet ef that pass, and brute force at m, so they
# take the same time where m^2 is some constant x ef x N. Measured in two runs (E11): 5.3 and 5.5 at
# 10K, 5.8 and 6.4 at 100K. One synthetic dataset, so measure it again on real data.
_SCAN_SWITCH = 6
_NO_FILTER = np.empty(0, dtype=bool)
_NO_FILTER.flags.writeable = False  # as a RowFilter's mask, or Numba would compile twice
_NO_LEVELS = np.empty(0, dtype=np.float32)  # of codes: there are none in a float32 store
_NO_LEVELS.flags.writeable = False  # as ScalarQuantizer's, for the same reason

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
    allowed: np.ndarray | None = None,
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

    `allowed` (one bool per node) limits what may be returned, not where the walk may go: every
    node is still a road to others, but only allowed ones join W. So the walk goes on until W
    holds ef allowed nodes and the nearest candidate is farther than all of them. If a share s
    of the nodes near the query is allowed, that is about 1 / s times as much work.

    Every comparison is on the pair (distance, node), so equal distances go to the lower
    node, as in FlatIndex: results never depend on the order of a neighbour list. The final W
    is exactly the ef nearest of the visited nodes (that are allowed).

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
    start = [pair for pair in candidates if allowed is None or allowed[pair[1]]]
    results = [(-d, -node) for d, node in heapq.nsmallest(ef, start)]
    heapq.heapify(results)

    while candidates:
        d_c, c = heapq.heappop(candidates)
        # Without a filter every candidate is a result too until there are ef of them, so the
        # first test only matters with one.
        if len(results) == ef and (d_c, c) > (-results[0][0], -results[0][1]):
            if trace is not None:
                trace.append(SearchStep(c, True, sorted(candidates), _sorted_results(results)))
            break
        new = [e for e in graph.neighbors(c, layer).tolist() if e not in visited]
        if new:
            visited.update(new)
            for d_e, e in zip(_score(distances, new), new, strict=True):
                full = len(results) == ef
                if full and (d_e, e) > (-results[0][0], -results[0][1]):
                    continue
                heapq.heappush(candidates, (d_e, e))
                if allowed is not None and not allowed[e]:
                    continue
                if full:
                    heapq.heapreplace(results, (-d_e, -e))  # drop the worst, add e: one sift
                else:
                    heapq.heappush(results, (-d_e, -e))
        if trace is not None:
            trace.append(SearchStep(c, False, sorted(candidates), _sorted_results(results)))

    found = _sorted_results(results)
    ids = np.array([node for _, node in found], dtype=np.int64)
    dists = np.array([d for d, _ in found], dtype=np.float32)
    return ids, dists


# --- choosing a node's links -------------------------------------------------------------


def select_simple(dists: np.ndarray, m: int) -> np.ndarray:
    """Positions of the m nearest candidates (the paper's Algorithm 3).

    Candidates arrive sorted nearest first (as search_layer returns them), so these are the
    first m positions.
    """
    return np.arange(min(m, len(dists)), dtype=np.int64)


def select_heuristic(dists: np.ndarray, pair: np.ndarray, m: int) -> np.ndarray:
    """Positions of the candidates the HNSW heuristic keeps (Algorithm 4), nearest first.

    dists[i] = d(q, candidate i), sorted ascending; pair[i, j] = d(candidate i, candidate j).
    Going nearest first, a candidate e is kept only if it is at least as close to q as to
    every candidate already kept: d(e, r) >= d(e, q) for each kept r. Otherwise r lies between
    q and e (r is nearer q, and nearer e than q is), and a search that reaches r can go on to
    e from there. So the links spread over different directions instead of crowding into the
    nearest clump, and a link towards another cluster is kept more often than by
    select_simple. It can keep fewer than m. O(C x m) comparisons for C candidates.
    """
    kept: list[int] = []
    for i in range(len(dists)):
        if len(kept) == m:
            break
        if not kept or bool((pair[i, kept] >= dists[i]).all()):
            kept.append(i)
    return np.array(kept, dtype=np.int64)


# --- the index ---------------------------------------------------------------------------


def _load_compiled(compiled: bool | None) -> ModuleType | None:
    """The hnsw_fast module, or None for the Python version.

    Imported here and not at the top of the file: Numba is optional, and importing it takes
    long enough to notice in commands that never touch an HNSW index.
    """
    if compiled is not None and not isinstance(compiled, bool):
        raise ValueError(f"compiled must be True, False or None, got {compiled!r}")
    if compiled is False:
        return None
    try:
        from vectorforge.indexes import hnsw_fast
    except ImportError as error:  # not installed, or it does not support this NumPy
        if compiled is None:
            return None
        raise ImportError(
            f"compiled=True needs Numba (pip install 'vectorforge[fast]'): {error}"
        ) from error
    return hnsw_fast


class HNSWIndex(Index):
    """Hierarchical Navigable Small World graph: find neighbours by walking a layered graph.

    Build (the paper's Algorithm 1): vectors are inserted one at a time, in row order. Each
    gets a random level (step 15). A greedy walk (ef = 1) through the layers above that level
    finds a starting point; then, on each of its own layers, search_layer with
    ef_construction finds candidates, M of them become its links, and each chosen node links
    back. A list that overflows (2M on layer 0, M above) is cut back with the same rule, from
    that node's point of view, which can leave the new link one-way.

    `selection` chooses the links:
      heuristic   keep a candidate only if it is closer to the new node than to every link
                  already kept (select_heuristic). Links spread over directions, so links
                  between clusters survive more often. More often is not always: nothing
                  guarantees that every node can be reached (DESIGN.md, step 17).
      simple      the M nearest candidates (select_simple), kept for comparison.

    Search (Algorithm 5): greedy from the entry point down to layer 1, then search_layer on
    layer 0 with ef = max(ef_search, k), and the k nearest of those. ef_search trades recall
    for speed; it can be changed without rebuilding, or passed per call.

    Search with a filter: the walk on layer 0 follows every node but returns only those that pass
    (search_layer's `allowed`). The fewer pass, the longer it walks, so below a certain number
    brute force on the ones that pass is faster, and exact (_SCAN_SWITCH: 5.5% of 100K vectors).
    If a walk ends with fewer than k although k pass, brute force answers that query too.

    Delete: a deleted node is taken out of the graph at once, and the lists that lose a link to it
    are repaired (_unlink), so no search walks over dead nodes. compact only renumbers.

    storage="int8" keeps 1 byte per number instead of 4 (vectorforge.quantize). The graph is built
    from the rounded vectors too: those are what a search meets, and what a loaded index still has
    when more are added. `build` finds the range of the values, so it comes before the first `add`.

    Graph nodes are the VectorStore's rows; results are mapped back to the user's ids. The
    graph depends on the insertion order and the seed (the levels): the same data, order and
    seed always give the same graph.

    `compiled` chooses who runs the inner loops: True for Numba's machine code (hnsw_fast), False
    for the Python code in this file, None (default) for compiled code if Numba is installed.
    Both make the same choices. The compiled walk keeps one sorted array instead of two heaps,
    O(ef) instead of O(log ef) per admitted node, which is faster for any usual ef. The first
    build or search after installing waits some seconds for the compiler.

    Complexity (N vectors, D dimensions, M links, v nodes visited by one search_layer):
        insert   on each of its layers: search_layer with ef_construction (v x D), the
                 heuristic's ef_c x ef_c distance matrix, and up to M links back, each of
                 which may shrink a list ((2M)^2 x D)
        build    N inserts; the paper reports O(N log N) in total
        search   one greedy search_layer per upper layer + one with ef_search on layer 0
        delete   O(N x M) per call to find the links to the deleted nodes, however few they are,
                 + up to 2M x 2M candidates x D for each list to repair: delete in batches
        compact  O(N x (D + M))
        memory   the store + the graph: (8M + 16) B per node plus upper rows, ~149 B at M = 16;
                 compiled code adds 4 B per node of visited marks
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        *,
        selection: str = "heuristic",
        storage: str = "float32",
        seed: int = 0,
        compiled: bool | None = None,
    ) -> None:
        """ef_construction must be at least M: fewer candidates than M cannot give M links."""
        _check_int("M", m, 2)
        _check_int("ef_construction", ef_construction, m)
        _check_int("ef_search", ef_search, 1)
        if selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}")
        check_searchable(storage)
        self._store = VectorStore(dim, metric, storage=storage)  # also validates all three
        self._m = int(m)
        self._m_l = level_multiplier(m)
        self._ef_construction = int(ef_construction)
        self._ef_search = int(ef_search)
        self._selection = selection
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._graph = LayeredGraph(self._m)
        # Only whether, not the module itself: an index must be picklable to reach other processes.
        self._compiled = _load_compiled(compiled) is not None
        self._marks = []  # visited marks that no walk is using now (_borrow_marks)

    # --- read-only information -----------------------------------------------------

    @property
    def dim(self) -> int:
        return self._store.dim

    @property
    def metric(self) -> str:
        return self._store.metric

    @property
    def storage(self) -> str:
        """How the vectors are kept: "float32" or "int8"."""
        return self._store.storage

    def __len__(self) -> int:
        return len(self._store)

    @property
    def nbytes(self) -> int:
        marks = sum(seen.marks.nbytes for seen in self._marks)
        return self._store.nbytes + self._graph.nbytes + marks

    @property
    def m(self) -> int:
        return self._m

    @property
    def ef_construction(self) -> int:
        return self._ef_construction

    @property
    def selection(self) -> str:
        return self._selection

    @property
    def compiled(self) -> bool:
        """True if the inner loops run as machine code, False if in Python."""
        return self._compiled

    @property
    def graph(self) -> LayeredGraph:
        """The graph itself, for inspection (layer sizes, degrees, reachability). Read only:
        changing its lists by hand would desynchronise it from the store."""
        return self._graph

    @property
    def ef_search(self) -> int:
        """Beam width of a search on layer 0. Change it freely: no rebuild needed."""
        return self._ef_search

    @ef_search.setter
    def ef_search(self, value: int) -> None:
        _check_int("ef_search", value, 1)
        self._ef_search = int(value)

    # --- building ----------------------------------------------------------------------

    def build(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Replace the contents with these vectors. Invalid data keeps the old index."""
        store = self._store.empty()
        # Validates everything first; normalises for cosine, and rounds for int8.
        rows = store.add_batch(ids, vectors, train=True)
        self._store = store
        self._graph = LayeredGraph(self._m, capacity=max(1, len(rows)))
        self._marks = []
        self._rng = np.random.default_rng(self._seed)  # the same seed rebuilds the same graph
        self._insert_rows(rows)

    def add(self, ids: ArrayLike, vectors: ArrayLike) -> None:
        """Insert more vectors into the existing graph (HNSW is built by insertion anyway)."""
        self._insert_rows(self._store.add_batch(ids, vectors))  # validates; all-or-nothing

    def _insert_rows(self, rows: np.ndarray) -> None:
        levels = draw_levels(self._rng, len(rows), self._m_l)
        for row, level in zip(rows.tolist(), levels.tolist(), strict=True):
            self._insert(row, level)

    def _insert(self, row: int, level: int) -> None:
        """Algorithm 1: link the vector stored in `row` into the graph on layers 0..level."""
        graph = self._graph
        entry, top = graph.entry_point, graph.max_level  # before add_node can change them
        node = graph.add_node(level)
        if node != row:
            raise RuntimeError(f"graph node {node} and store row {row} are out of step")
        if entry == EMPTY:
            return  # the first node: nothing to link to yet
        if self._compiled:
            with self._borrow_marks() as seen:
                _load_compiled(True).insert_node(
                    *self._compiled_state(), seen, node, level, entry, top,
                    self._m, self._ef_construction, self._selection == "heuristic",
                )  # fmt: skip
            return
        distances = self._distances_to(self._store.take([row])[0])
        ep = np.array([entry])
        for layer in range(top, level, -1):  # above the new node's level: only find a start
            ep = search_layer(graph, distances, ep, 1, layer)[0]
        for layer in range(min(top, level), -1, -1):  # its own layers: connect it
            cand, cand_d = search_layer(graph, distances, ep, self._ef_construction, layer)
            chosen = cand[self._select(cand, cand_d, self._m)]
            graph.set_neighbors(node, layer, chosen)
            for e in chosen.tolist():
                self._link_back(e, node, layer)
            ep = cand  # all candidates start the search one layer down

    def _link_back(self, e: int, node: int, layer: int) -> None:
        """Add `node` to e's list on `layer`; if that overflows, cut it back with the same rule."""
        links = np.append(self._graph.neighbors(e, layer), node)
        limit = self._graph.max_degree(layer)
        if len(links) > limit:
            d = self._distances_to(self._store.take([e])[0])(links)
            order = np.lexsort((links, d))  # nearest first, ties to the lower node
            links, d = links[order], d[order]
            links = links[self._select(links, d, limit)]  # may drop `node`: then one-way
        self._graph.set_neighbors(e, layer, links)

    def _select(self, cand: np.ndarray, cand_d: np.ndarray, m: int) -> np.ndarray:
        """Positions of the candidates to link to, by the index's selection rule."""
        if self._selection == "simple":
            return select_simple(cand_d, m)
        X, sq_norms = self._store.take(cand), self._store.sq_norms[cand]
        pair = store_distances(X, X, sq_norms, self.metric)
        return select_heuristic(cand_d, pair, m)

    def _compiled_state(self) -> tuple:
        """(space, graph arrays): what every hnsw_fast call works on, besides visited marks.

        Collected again for each call, because adding vectors can replace any of the arrays.
        """
        fast, store = _load_compiled(True), self._store
        levels = store.quantizer
        space = fast.Space(
            store.data,
            store.sq_norms,
            fast.METRIC_CODES[self.metric],
            _NO_LEVELS if levels is None else levels.low,
            _NO_LEVELS if levels is None else levels.step,
        )
        return space, self._graph.arrays()

    @contextmanager
    def _borrow_marks(self) -> Iterator[tuple]:
        """Visited marks (hnsw_fast.Seen) that nobody else uses until the `with` block ends.

        Used again and again, because making them costs O(N). So there are as many as there were
        walks at the same time, 4 bytes per node each. No lock is needed: list.pop and list.append
        are single steps that two threads cannot be inside of at once.
        """
        try:
            seen = self._marks.pop()
        except IndexError:  # none made yet, or all in use
            seen = None
        if seen is None or len(seen.marks) < self._graph.capacity:
            seen = _load_compiled(True).new_seen(self._graph.capacity)
        try:
            yield seen
        finally:
            self._marks.append(seen)

    def _distances_to(self, query: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        """distances(rows): from `query` (raw, or a stored vector) to those rows of the store."""
        take, sq_norms, metric = self._store.take, self._store.sq_norms, self.metric
        query = query[None, :]

        def distances(rows: np.ndarray) -> np.ndarray:
            return store_distances(query, take(rows), sq_norms[rows], metric)[0]

        return distances

    # --- deleting (see Index.delete and Index.compact) ------------------------------------

    @property
    def dead_fraction(self) -> float:
        return self._store.dead_fraction

    def delete(
        self, ids: ArrayLike, *, auto_compact: bool = True, link_back: bool = True
    ) -> None:  # fmt: skip
        """Delete vectors and repair the graph around them. Costs O(N x M) even for one id, so
        delete many in one call. link_back=False is kept for comparison (EXPERIMENTS.md, E10)."""
        rows = self._store.delete(ids)
        if len(rows):
            self._unlink(rows, link_back)
        if auto_compact:
            self._compact_if_needed()

    def compact(self) -> None:
        """The graph keeps its links under new numbers, so nothing is searched or built again."""
        if len(self._store.dead_rows):
            self._graph.compact(self._store.compact())
            self._marks = []  # sized for the old number of nodes

    def _unlink(self, rows: np.ndarray, link_back: bool) -> None:
        """Take nodes out of the graph and repair every list that had a link to one of them.

        Why repair: nodes are also the roads. In the chain A -> B -> C, deleting B would leave C
        out of reach. So, on each layer:
          1. _fill_gaps: a list that lost links gets new ones, chosen from the lists of the
             nodes it lost. Here A finds C in B's list.
          2. Its nodes link back to it where they have a free place, as after an insertion.
             Otherwise the new links are all one-way, and recall suffers (E10).
        The links that a list still has are kept: choosing the whole list again would drop
        some of them by the heuristic, and was worse.
        """
        graph = self._graph
        dead = np.zeros(len(graph), dtype=bool)
        dead[rows] = True
        if self._compiled:
            with self._borrow_marks() as seen:
                _load_compiled(True).unlink(
                    *self._compiled_state(), seen, dead, self._selection == "heuristic", link_back
                )
        else:
            for layer in range(graph.max_level + 1):
                nodes = [p for p in graph.linking_to(dead, layer).tolist() if not dead[p]]
                for node in nodes:
                    self._fill_gaps(node, layer, dead)
                for node in nodes if link_back else []:
                    for other in graph.neighbors(node, layer).tolist():
                        links = graph.neighbors(other, layer)
                        if len(links) < graph.max_degree(layer) and node not in links:
                            graph.set_neighbors(other, layer, np.append(links, node))
        graph.remove_nodes(rows)

    def _fill_gaps(self, node: int, layer: int, dead: np.ndarray) -> None:
        """Drop node's links to dead nodes, and fill the free places from those nodes' lists.

        Candidates are the live neighbours of the dead neighbours, nearest first. With the
        heuristic, one is linked only if it is at least as far from every link in the list as
        from the node itself (the rule of select_heuristic, starting with the links it has).
        """
        graph = self._graph
        links = graph.neighbors(node, layer)
        kept, gone = links[~dead[links]].tolist(), links[dead[links]].tolist()
        cand = np.unique(np.concatenate([graph.neighbors(x, layer) for x in gone]))
        cand = cand[~dead[cand] & (cand != node) & ~np.isin(cand, kept)]
        if len(cand):
            d = self._distances_to(self._store.take([node])[0])(cand)
            for i in np.lexsort((cand, d)).tolist():  # nearest first, ties to the lower node
                if len(kept) == graph.max_degree(layer):
                    break
                if self._selection == "heuristic" and kept:
                    to_kept = self._distances_to(self._store.take([cand[i]])[0])
                    if (to_kept(kept) < d[i]).any():
                        continue
                kept.append(int(cand[i]))
        graph.set_neighbors(node, layer, kept)

    # --- saving and loading (see Index.save and Index.load) ------------------------------

    def save(self, path: str | Path, *, metadata: np.ndarray | None = None) -> None:
        """`compiled` is not saved: it depends on the machine, not on the index.

        The random generator's state is, so that adding to the loaded index draws the levels
        that the saved one would have drawn next, and builds the same graph.
        """
        params = {
            "m": self._m,
            "ef_construction": self._ef_construction,
            "ef_search": self._ef_search,
            "selection": self._selection,
            "seed": self._seed,
        }
        state = {"entry_point": self._graph.entry_point, "rng": self._rng.bit_generator.state}
        header = {"type": "hnsw", **self._store.saved_header(), "params": params, "state": state}
        arrays = self._store.saved_arrays() | self._graph.saved_arrays()
        save_folder(path, header, arrays, metadata)

    @classmethod
    def load(cls, path: str | Path, *, mmap: bool = False, compiled: bool | None = None) -> Self:
        """O(N x M) with mmap: ids and the graph, whose links are all checked before compiled
        code follows them. Plus O(ND) without mmap. `compiled` is as in the constructor."""
        _load_compiled(compiled)  # a bad value or a missing Numba is not the files' fault
        header, arrays = load_folder(path, "hnsw", mmap=mmap)
        with rebuilding(path):
            index = cls(header["dim"], header["metric"], **header["params"], compiled=compiled)
            index._store = VectorStore.from_saved(header, arrays)
            state = header["state"]
            index._graph = LayeredGraph.from_saved(
                index._m, index._store.n_rows, state["entry_point"], arrays
            )
            if not np.array_equal(index._graph.levels < 0, index._store.row_to_id < 0):
                raise ValueError("levels and ids do not agree on which rows are deleted")
            index._rng.bit_generator.state = state["rng"]
        return index

    # --- searching ---------------------------------------------------------------------

    def search(
        self,
        query: ArrayLike,
        k: int,
        *,
        ef_search: int | None = None,
        allowed: RowFilter | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest neighbours of one query that the graph walk finds."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError(f"query must have shape (D,), got {query.shape}; use search_batch")
        ids, dists = self.search_batch(query[None, :], k, ef_search=ef_search, allowed=allowed)
        return ids[0], dists[0]

    def search_batch(
        self,
        queries: ArrayLike,
        k: int,
        *,
        ef_search: int | None = None,
        allowed: RowFilter | None = None,
        n_threads: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ids (Q, k) and distances (Q, k), best first, padded with -1 / +inf.

        One query at a time: each walks its own path through the graph. Compiled code gets a whole
        chunk of queries in one call, which only saves the cost of calling it once per query.

        Several threads help only the compiled version. The Python version keeps the GIL.
        """
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"queries must have shape (Q, {self.dim}), got {queries.shape}")
        ef = self._ef_search if ef_search is None else ef_search
        _check_int("ef_search", ef, 1)
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
            raise ValueError(f"k must be a non-negative integer, got {k!r}")
        self._check_filter(allowed)
        ids = np.full((len(queries), k), MISSING_ID, dtype=np.int64)
        dists = np.full((len(queries), k), np.inf, dtype=np.float32)
        if len(self) == 0 or k == 0:
            return ids, dists
        ef = max(int(ef), int(k))
        if allowed is None:
            self._walk(queries, k, ef, None, ids, dists, n_threads)
            return ids, dists
        passing = len(allowed.rows)
        if passing**2 <= _SCAN_SWITCH * ef * len(self):
            return scan(self._store, queries, k, allowed, n_threads)
        self._walk(queries, k, min(ef, passing), allowed.mask, ids, dists, n_threads)
        short = np.flatnonzero((ids != MISSING_ID).sum(axis=1) < min(k, passing))
        if len(short):  # some nodes cannot be reached from the entry point (E6)
            ids[short], dists[short] = scan(self._store, queries[short], k, allowed, n_threads)
        return ids, dists

    def _walk(
        self,
        queries: np.ndarray,
        k: int,
        ef: int,
        allowed: np.ndarray | None,
        ids: np.ndarray,
        dists: np.ndarray,
        n_threads: int,
    ) -> None:
        """Walk the graph for each query, and write what it finds into ids and dists."""
        row_to_id = self._store.row_to_id
        if self._compiled:
            # A copy in one fixed memory layout: Numba compiles again for every new layout.
            queries = np.array(
                normalize(queries) if self.metric == "cosine" else queries, order="C"
            )
            search_rows, state = _load_compiled(True).search_rows, self._compiled_state()
            found_rows = np.full_like(ids, MISSING_ID)

            def walk_chunk(start: int, stop: int) -> None:
                with self._borrow_marks() as seen:
                    search_rows(
                        *state, seen, queries[start:stop], int(k), ef,
                        self._graph.entry_point, self._graph.max_level,
                        _NO_FILTER if allowed is None else allowed,
                        found_rows[start:stop], dists[start:stop],
                    )  # fmt: skip

            run_chunks(walk_chunk, len(queries), CHUNK_QUERIES, n_threads)
            found = found_rows != MISSING_ID
            ids[found] = row_to_id[found_rows[found]]
            return

        def walk_chunk(start: int, stop: int) -> None:
            for i in range(start, stop):
                rows, d = self._search_rows(queries[i], ef, allowed)
                ids[i, : len(rows[:k])] = row_to_id[rows[:k]]
                dists[i, : len(rows[:k])] = d[:k]

        run_chunks(walk_chunk, len(queries), CHUNK_QUERIES, n_threads)

    def _search_rows(
        self, query: np.ndarray, ef: int, allowed: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Algorithm 5: greedy down to layer 1, then search_layer with ef on layer 0."""
        graph = self._graph
        distances = self._distances_to(query)
        ep = np.array([graph.entry_point])
        for layer in range(graph.max_level, 0, -1):
            ep = search_layer(graph, distances, ep, 1, layer)[0]
        return search_layer(graph, distances, ep, ef, 0, allowed=allowed)
