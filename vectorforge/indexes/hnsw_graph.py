"""LayeredGraph: the neighbour lists behind HNSW, one per layer per node, and the random levels
that decide how many layers each node lives on.

Structure only. Searching the graph is step 16 and choosing the links is step 17; this module
holds no vectors and computes no distances.
"""

import math
from collections import deque
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

EMPTY = -1  # an unused neighbour slot, and the entry point of an empty graph


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def level_multiplier(m: int) -> float:
    """mL = 1 / ln(M). With it P(level >= l) = M^-l, so each layer holds ~1/M of the one below.

    M = 1 would give ln(1) = 0 and an infinite mL (every node on infinitely many layers), so M
    must be at least 2.
    """
    _check_int("M", m, 2)
    return 1.0 / math.log(m)


def draw_levels(rng: np.random.Generator, n: int, m_l: float) -> np.ndarray:
    """n random levels floor(-ln(U) x mL), U uniform in (0, 1], as int32.

    -ln(U) is exponentially distributed, so P(level >= l) = P(U <= e^(-l / mL)) = M^-l.
    rng.random() returns [0, 1); 1 minus that is (0, 1], so the log never sees 0 (ln 0 = -inf).
    The smallest U is 2^-53, so no level is above 53, even at M = 2.
    """
    _check_int("n", n, 0)
    if not (math.isfinite(m_l) and m_l > 0):
        raise ValueError(f"mL must be a positive finite number, got {m_l!r}")
    u = 1.0 - rng.random(int(n))
    return np.floor(-np.log(u) * m_l).astype(np.int32)


def _grown(array: np.ndarray, rows: int, fill: int) -> np.ndarray:
    """A copy of `array` with `rows` rows; the new rows hold `fill`."""
    out = np.full((rows, *array.shape[1:]), fill, dtype=array.dtype)
    out[: array.shape[0]] = array
    return out


class GraphArrays(NamedTuple):
    """The arrays a LayeredGraph is made of (its docstring gives the layout), for compiled code.

    Numba cannot use a Python object such as LayeredGraph, but it can use a tuple of arrays.
    """

    links0: np.ndarray
    count0: np.ndarray
    levels: np.ndarray
    upper_start: np.ndarray
    upper: np.ndarray
    upper_count: np.ndarray


class LayeredGraph:
    """Neighbour lists on layers 0..level for every node, in fixed-size int32 arrays.

    A node's level is drawn once (draw_levels) and fixes which lists it has: layer 0, where
    every node lives and the final, precise search runs, with up to 2M neighbours; and layers
    1..level, which hold fewer and fewer nodes and only steer the search towards the right
    region, with up to M neighbours. The entry point is the first node that reached the
    highest level: every search starts there.

    Node ids are 0, 1, 2, ... in insertion order, the same as rows of the VectorStore.

    Layout (n nodes; capacity >= n, doubled when full, like a Python list):
      links0[i, :count0[i]]        node i's layer-0 neighbours: (capacity, 2M), padded with -1
      levels[i]                    node i's top layer
      upper[upper_start[i] + l - 1, :upper_count[...]]
                                   node i's layer-l neighbours, l = 1..levels[i]: node i owns
                                   levels[i] consecutive rows of M slots
    Fixed-size rows keep each list contiguous: reading it is one slice, and X[ids] gathers all
    the neighbours' vectors at once. Plain arrays also save as .npy files, without pickle.

    An edge on layer l must point to a node that lives on layer l, or a search could step onto
    a node with no list there. set_neighbors refuses such edges, self-loops and repeats.

    Complexity (n nodes, M links):
        add_node         O(1) amortised (an O(n) copy each time the arrays double)
        neighbors        O(1): a view, no copy
        set_neighbors    O(M), checks included
        layer_sizes      O(n)
        reachable        O(nodes + links on the layer): one BFS
        memory           (8M + 16) B per node of capacity, plus (4M + 4) B per upper row;
                         a node has 1 / (M - 1) upper rows on average: ~149 B per node at M = 16
    """

    def __init__(self, m: int, capacity: int = 1024) -> None:
        _check_int("M", m, 2)
        _check_int("capacity", capacity, 1)
        self._m = int(m)
        capacity = int(capacity)
        self._n = 0
        self._links0 = np.full((capacity, 2 * self._m), EMPTY, dtype=np.int32)
        self._count0 = np.zeros(capacity, dtype=np.int32)
        self._levels = np.zeros(capacity, dtype=np.int32)
        self._upper_start = np.zeros(capacity, dtype=np.int64)
        rows = capacity // (self._m - 1)  # the expected number of upper rows for `capacity` nodes
        self._upper = np.full((rows, self._m), EMPTY, dtype=np.int32)
        self._upper_count = np.zeros(rows, dtype=np.int32)
        self._n_upper = 0  # upper rows in use
        self._entry = EMPTY
        self._max_level = -1

    def __len__(self) -> int:
        return self._n

    @property
    def m(self) -> int:
        return self._m

    @property
    def entry_point(self) -> int:
        """The node every search starts from (-1 while the graph is empty)."""
        return self._entry

    @property
    def max_level(self) -> int:
        """The entry point's level, the highest layer in the graph (-1 while empty)."""
        return self._max_level

    @property
    def levels(self) -> np.ndarray:
        """Every node's top layer, as a read-only int32 view."""
        view = self._levels[: self._n]
        view.flags.writeable = False
        return view

    @property
    def nbytes(self) -> int:
        """Bytes held by the graph's arrays: the allocated capacity, not only the part in use."""
        return sum(a.nbytes for a in self.arrays())

    @property
    def capacity(self) -> int:
        """How many nodes fit before the arrays have to grow."""
        return self._levels.shape[0]

    def arrays(self) -> GraphArrays:
        """The graph's own arrays at full capacity: no copy, and writable.

        For hnsw_fast only. Writing to them skips every check that set_neighbors makes, so the
        writer has to keep the rules itself. Ask again after add_node: growing replaces them.
        """
        return GraphArrays(
            self._links0, self._count0, self._levels,
            self._upper_start, self._upper, self._upper_count,
        )  # fmt: skip

    def max_degree(self, layer: int) -> int:
        """2M on layer 0, M above: layer 0 does the precise search and needs the extra links."""
        _check_int("layer", layer, 0)
        return 2 * self._m if layer == 0 else self._m

    def add_node(self, level: int) -> int:
        """Add a node with no neighbours yet on layers 0..level; return its id."""
        _check_int("level", level, 0)
        level = int(level)
        node = self._n
        if node == self._levels.shape[0]:
            self._grow_nodes(2 * node)
        if self._n_upper + level > self._upper.shape[0]:
            self._grow_upper(max(2 * self._upper.shape[0], self._n_upper + level))
        self._levels[node] = level
        self._upper_start[node] = self._n_upper
        self._n_upper += level
        self._n += 1
        if level > self._max_level:  # strictly higher: on a tie the older entry point stays
            self._entry, self._max_level = node, level
        return node

    def neighbors(self, node: int, layer: int) -> np.ndarray:
        """node's neighbours on `layer`, as a read-only int32 view (no copy).

        The view shows the arrays as they are now: copy it to keep it past the next
        set_neighbors or add_node.
        """
        links, counts, row = self._slot(node, layer)
        view = links[row, : counts[row]]
        view.flags.writeable = False
        return view

    def set_neighbors(self, node: int, layer: int, ids: ArrayLike) -> None:
        """Replace node's neighbour list on `layer` by `ids`, kept in the order given."""
        links, counts, row = self._slot(node, layer)
        ids = np.asarray(ids)
        if ids.ndim != 1 or (ids.size and not np.issubdtype(ids.dtype, np.integer)):
            raise ValueError("neighbour ids must be a 1-D array of integers")
        limit = self.max_degree(layer)
        if ids.size > limit:
            raise ValueError(f"layer {layer} allows at most {limit} neighbours, got {ids.size}")
        if ids.size:
            if ids.min() < 0 or ids.max() >= self._n:
                raise ValueError(f"neighbour ids must be nodes 0..{self._n - 1}")
            if (ids == node).any():
                raise ValueError(f"node {node} cannot be its own neighbour")
            if np.unique(ids).size != ids.size:
                raise ValueError("neighbour ids must not repeat")
            too_low = self._levels[ids] < layer
            if too_low.any():
                raise ValueError(f"node {ids[too_low][0]} does not live on layer {layer}")
        links[row, : ids.size] = ids
        links[row, ids.size :] = EMPTY
        counts[row] = ids.size

    def layer_sizes(self) -> np.ndarray:
        """Number of nodes on each layer 0..max_level (a node on layer l is on all below it)."""
        exactly = np.bincount(self._levels[: self._n], minlength=self._max_level + 1)
        return exactly[::-1].cumsum()[::-1]

    def nodes_on(self, layer: int) -> np.ndarray:
        """The nodes that live on `layer` (level >= layer), in id order."""
        _check_int("layer", layer, 0)
        return np.flatnonzero(self._levels[: self._n] >= layer)

    def degrees(self, layer: int) -> np.ndarray:
        """Number of links of each node on `layer`, in the order of nodes_on(layer)."""
        nodes = self.nodes_on(layer)
        if layer == 0:
            return self._count0[nodes].copy()
        return self._upper_count[self._upper_start[nodes] + layer - 1]

    def reachable(self, layer: int, start: int | None = None) -> np.ndarray:
        """Nodes a walk along links on `layer` can reach from `start`, in id order.

        Breadth-first search (BFS): visit everything one link away, then two, and so on,
        with a queue. Links are one-way, so this follows out-links only. `start` defaults to
        the entry point, where every search begins. O(nodes + links on the layer).
        """
        if start is None:
            start = self._entry
            if start == EMPTY:
                return np.empty(0, dtype=np.int64)
        self._slot(start, layer)  # checks that start exists and lives on this layer
        seen = np.zeros(self._n, dtype=bool)
        seen[start] = True
        queue = deque([int(start)])
        while queue:
            node = queue.popleft()
            for nb in self.neighbors(node, layer).tolist():
                if not seen[nb]:
                    seen[nb] = True
                    queue.append(nb)
        return np.flatnonzero(seen)

    def _slot(self, node: int, layer: int) -> tuple[np.ndarray, np.ndarray, int]:
        """(links, counts, row) that hold node's list on `layer`, after checking both."""
        if (
            isinstance(node, bool)
            or not isinstance(node, int | np.integer)
            or not 0 <= node < self._n
        ):
            raise IndexError(f"node {node!r} is not in the graph ({self._n} nodes)")
        _check_int("layer", layer, 0)
        level = int(self._levels[node])
        if layer > level:
            raise ValueError(f"node {node} lives on layers 0..{level}, not on layer {layer}")
        if layer == 0:
            return self._links0, self._count0, int(node)
        return self._upper, self._upper_count, int(self._upper_start[node]) + int(layer) - 1

    def _grow_nodes(self, capacity: int) -> None:
        self._links0 = _grown(self._links0, capacity, EMPTY)
        self._count0 = _grown(self._count0, capacity, 0)
        self._levels = _grown(self._levels, capacity, 0)
        self._upper_start = _grown(self._upper_start, capacity, 0)

    def _grow_upper(self, rows: int) -> None:
        self._upper = _grown(self._upper, rows, EMPTY)
        self._upper_count = _grown(self._upper_count, rows, 0)
