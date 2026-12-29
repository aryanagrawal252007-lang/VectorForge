"""Deleting vectors: they never come back in a search, the others are still found, and compacting
changes nothing but the memory."""

import json

import numpy as np
import pytest

from vectorforge.datasets import gaussian_mixture
from vectorforge.engine import VectorForge
from vectorforge.evaluation import recall_at_k
from vectorforge.indexes.base import COMPACT_ABOVE
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.hnsw_graph import LayeredGraph
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.ivf_pq import IVFPQIndex
from vectorforge.indexes.lsh import LSHIndex
from vectorforge.persistence import HEADER, IndexFileError
from vectorforge.store import VectorStore

METRICS = ["l2", "cosine", "dot"]
DIM, N, CELLS = 12, 400, 9

try:
    import numba  # noqa: F401
except ImportError:
    COMPILED = [False]
else:
    COMPILED = [False, True]

# With these settings every index can find everything: all cells probed, ef_search above N, and with
# one bit per code both buckets of a table.
KINDS = {
    "flat": lambda metric="l2": FlatIndex(DIM, metric),
    "ivf": lambda metric="l2": IVFIndex(DIM, metric, nlist=CELLS, nprobe=CELLS),
    "ivfpq": lambda metric="l2": IVFPQIndex(  # re-ranks all candidates, so exact too
        DIM, metric, CELLS, CELLS, m=1, rerank=2_000, storage="float32"
    ),
    "lsh": lambda metric="l2": LSHIndex(DIM, metric, n_tables=3, n_bits=1, n_probes=2),
} | {
    f"hnsw, {'compiled' if c else 'python'}": lambda metric="l2", c=c: HNSWIndex(
        DIM, metric, m=6, ef_construction=40, ef_search=500, compiled=c
    )
    for c in COMPILED
}

rng = np.random.default_rng(0)
X = rng.standard_normal((N, DIM), dtype=np.float32)
IDS = rng.permutation(10_000)[:N]  # ids that are not row numbers
QUERIES = rng.standard_normal((20, DIM), dtype=np.float32)
GONE = rng.permutation(N)[:120]  # the rows deleted by most tests: 30%
LEFT = np.setdiff1d(np.arange(N), GONE)


def built(kind, metric="l2"):
    index = KINDS[kind](metric)
    index.build(IDS, X)
    return index


def with_deletes(kind, metric="l2"):
    index = built(kind, metric)
    index.delete(IDS[GONE], auto_compact=False)
    return index


def exact(rows, metric="l2", k=10):
    """The right answers over these rows, from an index that never held anything else."""
    fresh = FlatIndex(DIM, metric)
    fresh.build(IDS[rows], X[rows])
    return fresh.search_batch(QUERIES, k)


def load(index, path, **options):
    """A saved index, with HNSW's loops in the same version as `index`: then even the last digit
    of a distance is the same."""
    if isinstance(index, HNSWIndex):
        options["compiled"] = index.compiled
    return type(index).load(path, **options)


def assert_same(a, b):
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left, right)


def lists(index):
    graph = index.graph
    return [
        [graph.neighbors(node, layer).tolist() for layer in range(graph.levels[node] + 1)]
        for node in range(len(graph))
    ]


# --- the store: tombstones and compaction ---------------------------------------------------


def test_the_example_from_the_lesson():
    store = VectorStore(2)
    store.add_batch([10, 11, 12, 13], [[0, 0], [1, 0], [2, 0], [3, 0]])
    assert store.delete([11]).tolist() == [1]
    assert store.row_to_id.tolist() == [10, -1, 12, 13]
    assert (len(store), store.n_rows, store.dead_rows.tolist()) == (3, 4, [1])
    assert store.vectors[1].tolist() == [1, 0]  # its numbers are still there
    assert store.row_of(13) == 3  # nobody moved
    assert store.compact().tolist() == [0, 2, 3]
    assert store.row_to_id.tolist() == [10, 12, 13] and store.row_of(13) == 2
    assert (len(store), store.n_rows, store.dead_fraction) == (3, 3, 0)
    assert store.vectors.tolist() == [[0, 0], [2, 0], [3, 0]]  # now they are gone


@pytest.mark.parametrize("kind", KINDS)
def test_a_bad_delete_changes_nothing(kind):
    index = built(kind)
    before = index.search_batch(QUERIES, 10)
    for ids, message in (
        ([int(IDS[0]), 10_001], "ids not in the store"),  # one known, one unknown
        ([int(IDS[0])] * 2, "more than once"),
        ([-1], "non-negative"),
        ([1.5], "must be integers"),
        ([[1]], "1-D"),
    ):
        with pytest.raises(ValueError, match=message):
            index.delete(ids)
    index.delete([])
    assert len(index) == N and index.dead_fraction == 0
    assert_same(index.search_batch(QUERIES, 10), before)
    index.delete(IDS[:1])
    with pytest.raises(ValueError, match="ids not in the store"):
        index.delete(IDS[:1])  # twice


# --- every index ----------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_deleted_ids_never_come_back(tmp_path, kind, metric):
    """Asked with the deleted vectors themselves, and for more results than there are."""
    index = with_deletes(kind, metric)
    assert len(index) == N - len(GONE)
    index.save(tmp_path / "idx")
    loaded = [load(index, tmp_path / "idx", mmap=mmap) for mmap in (False, True)]
    compacted = with_deletes(kind, metric)
    compacted.compact()
    for each in (index, *loaded, compacted):
        ids, dists = each.search_batch(X[GONE[:25]], N)
        assert not np.isin(ids, IDS[GONE]).any()
        assert (np.isinf(dists) == (ids == -1)).all()  # what is missing is plain padding
        assert (np.isin(ids, IDS[LEFT]) | (ids == -1)).all()
        assert (ids != -1).sum(axis=1).tolist() == [len(LEFT)] * 25  # and all others are found


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_the_others_are_still_found(kind, metric):
    ids, dists = with_deletes(kind, metric).search_batch(QUERIES, 10)
    want_ids, want_dists = exact(LEFT, metric)
    np.testing.assert_array_equal(ids, want_ids)
    np.testing.assert_allclose(dists, want_dists, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("metric", METRICS)
def test_brute_force_after_deletes_equals_a_fresh_index_bit_for_bit(metric):
    index = with_deletes("flat", metric)
    index.compact()
    assert_same(index.search_batch(QUERIES, 10), exact(LEFT, metric))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_compacting_changes_no_result(kind, metric):
    index = with_deletes(kind, metric)
    if kind.startswith("hnsw"):
        index.ef_search = 12  # a narrow walk, which would show a graph that had changed
        links = [
            [[int(index._store.row_to_id[e]) for e in one] for one in node]
            for row, node in enumerate(lists(index))
            if index._store.row_to_id[row] != -1
        ]
    ids, dists = index.search_batch(QUERIES, 10)
    memory = index.nbytes
    index.compact()
    assert index.dead_fraction == 0 and len(index) == index._store.n_rows == len(LEFT)
    assert index.nbytes < 0.8 * memory
    after_ids, after_dists = index.search_batch(QUERIES, 10)
    np.testing.assert_array_equal(after_ids, ids)
    np.testing.assert_allclose(after_dists, dists, rtol=1e-5, atol=1e-5)
    if kind.startswith("hnsw"):  # the same lists in the same order, under new numbers
        assert links == [
            [[int(index._store.row_to_id[e]) for e in one] for one in node] for node in lists(index)
        ]


@pytest.mark.parametrize("kind", KINDS)
def test_compacting_by_itself_above_one_fifth(kind):
    at_limit = int(COMPACT_ABOVE * N)
    index = built(kind)
    index.delete(IDS[:at_limit])
    assert index.dead_fraction == COMPACT_ABOVE  # not above it yet
    index.delete(IDS[at_limit : at_limit + 1])
    assert index.dead_fraction == 0 and index._store.n_rows == N - at_limit - 1
    index = built(kind)
    index.delete(IDS[: N // 2], auto_compact=False)
    assert index.dead_fraction == 0.5
    index.add([20_000], X[:1])  # adding does not compact either
    assert index._store.n_rows == N + 1


@pytest.mark.parametrize("auto_compact", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_deleted_id_can_be_used_again(kind, auto_compact):
    index = built(kind)
    index.delete(IDS[GONE], auto_compact=auto_compact)
    index.add(IDS[GONE], 5 + X[GONE])  # the same ids, other vectors
    assert len(index) == N
    missed = IDS[GONE][index.search_batch(5 + X[GONE], 1)[0][:, 0] != IDS[GONE]]
    if not kind.startswith("hnsw"):
        assert len(missed) == 0
        return
    # With M = 6, plain insertion leaves one of these vectors (2887) without any incoming link, for
    # every seed tried (E6 explains how). Deletes must not add to that: an index that never held
    # the deleted vectors misses the same one.
    fresh = KINDS[kind]()
    fresh.build(IDS[LEFT], X[LEFT])
    fresh.add(IDS[GONE], 5 + X[GONE])
    also = IDS[GONE][fresh.search_batch(5 + X[GONE], 1)[0][:, 0] != IDS[GONE]]
    np.testing.assert_array_equal(missed, also)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_delete_everything_then_start_again(tmp_path, kind, compact):
    index = built(kind)
    index.delete(IDS, auto_compact=compact)
    assert len(index) == 0
    index.save(tmp_path / "idx")
    for each in (index, load(index, tmp_path / "idx")):
        ids, dists = each.search_batch(QUERIES, 3)
        assert (ids == -1).all() and np.isinf(dists).all()
        each.add(IDS, X)
        np.testing.assert_array_equal(each.search_batch(QUERIES, 10)[0], exact(np.arange(N))[0])


@pytest.mark.parametrize("kind", KINDS)
def test_many_small_adds_and_deletes(tmp_path, kind):
    """Against brute force over a plain dict, with a save and load every few steps."""
    steps = np.random.default_rng(1)
    index, truth, new_id = built(kind), dict(zip(IDS.tolist(), X, strict=True)), 10_000
    for step in range(30):
        gone = steps.choice(list(truth), 25, replace=False)
        index.delete(gone)
        for i in gone.tolist():
            del truth[i]
        fresh = steps.standard_normal((20, DIM), dtype=np.float32)
        index.add(np.arange(new_id, new_id + 20), fresh)
        truth |= zip(range(new_id, new_id + 20), fresh, strict=True)
        new_id += 20
        if step % 10 == 5:
            index.save(tmp_path / "idx")  # loading checks the whole graph
            index = load(index, tmp_path / "idx", mmap=step == 15)
    flat = FlatIndex(DIM)
    flat.build(list(truth), list(truth.values()))
    assert len(index) == len(truth) == N - 150
    wrong = (index.search_batch(QUERIES, 10)[0] != flat.search_batch(QUERIES, 10)[0]).sum()
    assert wrong == 0 if kind in ("flat", "ivf", "ivfpq") else wrong <= 2


# --- IVF's empty cells -------------------------------------------------------------------------


def four_cells(nprobe=1):
    """Four far groups on a line (x = 0, 10, 20, 30), 20 vectors each: one cell per group."""
    points = np.random.default_rng(1).normal(0, 0.1, (80, 2)).astype(np.float32)
    points[:, 0] += np.repeat([0, 10, 20, 30], 20)
    index = IVFIndex(2, nlist=4, nprobe=nprobe)
    index.build(np.arange(80), points)
    assert sorted(index.cell_sizes) == [20] * 4
    return index, points


def test_a_search_skips_empty_cells(tmp_path):
    index, points = four_cells()
    index.delete(np.arange(20), auto_compact=False)  # the group at x = 0
    query = np.zeros((1, 2), dtype=np.float32)
    exact = FlatIndex(2)
    exact.build(np.arange(20, 80), points[20:])
    want = exact.search_batch(query, 5)  # all at x = 10: one probe is enough
    index.save(tmp_path / "idx")
    compacted = IVFIndex.load(tmp_path / "idx")
    compacted.compact()
    for current in (index, IVFIndex.load(tmp_path / "idx"), compacted):
        assert_same(current.search_batch(query, 5), want)
        cells = current.probe(query, nprobe=4)[0]
        assert sorted(cells) == [0, 1, 2, 3]  # every cell is still ranked, the empty one last
        assert current.cell_sizes[cells].tolist() == [20, 20, 20, 0]


def test_an_empty_cell_that_gets_a_vector_is_searched_again():
    index, _ = four_cells()
    index.delete(np.arange(20), auto_compact=False)
    index.add([500], [[0.0, 0.0]])
    ids, dists = index.search([0.0, 0.0], 3)
    assert ids.tolist() == [500, -1, -1]  # one probe: only the cell at x = 0, which holds one
    assert dists[0] == 0


def test_ivf_recall_after_deleting_whole_clusters():
    """Against an index built from what is left, over the queries whose own cluster is gone."""
    draw = np.random.default_rng(3)
    centres = draw.standard_normal((40, 32), dtype=np.float32)
    vectors, cluster = gaussian_mixture(8_000, centres, 0.5, draw)
    queries, own = gaussian_mixture(300, centres, 0.5, draw)
    queries = queries[own < 16]
    index = IVFIndex(32, nlist=80, nprobe=8)
    index.build(np.arange(8_000), vectors)
    index.delete(np.flatnonzero(cluster < 16), auto_compact=False)
    left = np.flatnonzero(cluster >= 16)
    exact, again = FlatIndex(32), IVFIndex(32, nlist=80, nprobe=8)
    exact.build(left, vectors[left])
    again.build(left, vectors[left])
    truth = exact.search_batch(queries, 10)[0]
    found = index.search_batch(queries, 10)[0]
    assert (found >= 0).all()  # 8 cells with vectors in them always hold 10 here
    # 0.970 against 0.942. Before empty cells were skipped, IVF was far behind a rebuild (E10).
    rebuilt = again.search_batch(queries, 10)[0]
    assert recall_at_k(found, truth, 10) > recall_at_k(rebuilt, truth, 10) - 0.02


# --- the HNSW graph --------------------------------------------------------------------------


@pytest.mark.parametrize("link_back", [False, True])
@pytest.mark.parametrize("compiled", COMPILED)
def test_the_chain_from_the_lesson(compiled, link_back):
    """A -> B -> C, all one-way. Deleting B must give A the link to C, and C one back to A."""
    index = HNSWIndex(2, m=2, ef_construction=4, compiled=compiled, seed=3)
    index.build([0, 1, 2], [[0, 0], [1, 0], [2, 0]])
    a, b, c = 0, 1, 2
    index.graph.set_neighbors(a, 0, [b])
    index.graph.set_neighbors(b, 0, [c])
    index.graph.set_neighbors(c, 0, [])
    index.delete([b], auto_compact=False, link_back=link_back)
    assert index.graph.neighbors(a, 0).tolist() == [c]
    assert index.graph.neighbors(c, 0).tolist() == ([a] if link_back else [])
    assert index.graph.levels[b] == -1
    with pytest.raises(ValueError, match="node 1 was deleted"):
        index.graph.neighbors(b, 0)


@pytest.mark.parametrize("compiled", COMPILED)
def test_live_links_are_kept_and_only_gaps_are_filled(compiled):
    index = built(f"hnsw, {'compiled' if compiled else 'python'}")
    before = lists(index)
    index.delete(IDS[GONE], auto_compact=False, link_back=False)
    dead = set(GONE.tolist())
    for node, after in enumerate(lists(index)):
        if node in dead:
            assert after == []
            continue
        for layer, links in enumerate(after):
            old = before[node][layer]
            live = [e for e in old if e not in dead]
            assert links[: len(live)] == live
            new = set(links) - set(old)
            assert not new or len(live) < len(old)  # untouched lists stay untouched
            from_the_dead = {e for x in old if x in dead for e in before[x][layer]}
            assert new <= from_the_dead - dead - {node}


@pytest.mark.skipif(len(COMPILED) < 2, reason="needs Numba")
@pytest.mark.parametrize("selection", ["heuristic", "simple"])
@pytest.mark.parametrize("metric", METRICS)
def test_compiled_repair_gives_the_same_graph(metric, selection):
    pair = []
    for compiled in (False, True):
        index = HNSWIndex(DIM, metric, m=4, ef_construction=20, selection=selection,
                          compiled=compiled)  # fmt: skip
        index.build(IDS, X)
        for part in np.array_split(GONE, 3):
            index.delete(IDS[part])
        index.add(IDS[GONE], X[GONE])
        pair.append(index)
    python, compiled = pair
    assert lists(python) == lists(compiled)
    assert python.graph.entry_point == compiled.graph.entry_point


@pytest.mark.parametrize("compiled", COMPILED)
def test_deleting_the_entry_point_again_and_again(compiled):
    index = built(f"hnsw, {'compiled' if compiled else 'python'}")
    left = N
    while left:
        entry, levels = index.graph.entry_point, index.graph.levels
        assert index.graph.max_level == levels[entry] == levels.max()
        ids = index.search(X[entry], 1)[0]
        assert ids[0] == index._store.row_to_id[entry]
        gone = [entry, *np.flatnonzero((levels >= 0) & (np.arange(len(levels)) != entry))[:19]]
        index.delete(index._store.row_to_id[gone], auto_compact=False)
        left -= len(gone)
    assert (index.graph.entry_point, index.graph.max_level) == (-1, -1)
    assert index.graph.layer_sizes().tolist() == []


def clusters(n=3000, per_cluster=100, dim=16):
    source = np.random.default_rng(2)
    centres = source.standard_normal((n // per_cluster, dim), dtype=np.float32)
    vectors, labels = gaussian_mixture(n, centres, 0.3, source)
    return vectors, labels, gaussian_mixture(200, centres, 0.3, source)[0]


def recall(index, queries, exact_ids):
    ids = index.search_batch(queries, 10)[0]
    return np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(ids, exact_ids, strict=True)])


@pytest.mark.parametrize("what", ["random", "clusters"])
def test_recall_after_deleting_a_tenth(what):
    """The step's check: less than 2 points lost. The exact answers are those of the vectors
    that are left. Whole clusters: against a rebuild, because the question itself is harder."""
    vectors, labels, queries = clusters()
    n = len(vectors)
    index, flat, again = HNSWIndex(16, m=8), FlatIndex(16), HNSWIndex(16, m=8)
    index.build(np.arange(n), vectors)
    flat.build(np.arange(n), vectors)
    before = recall(index, queries, flat.search_batch(queries, 10)[0])
    if what == "random":
        dead = np.random.default_rng(3).permutation(n)[: n // 10]
    else:
        dead = np.flatnonzero(labels < 3)  # 3 of the 30 clusters
    for each in (index, flat):
        each.delete(dead)
    left = np.setdiff1d(np.arange(n), dead)
    again.build(left, vectors[left])
    truth = flat.search_batch(queries, 10)[0]
    compare = before if what == "random" else recall(again, queries, truth)
    assert recall(index, queries, truth) > compare - 0.02
    assert len(index.graph.reachable(0)) == len(left)  # nobody was cut off


# --- saved indexes with tombstones --------------------------------------------------------------


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_loading_tombstones_and_going_on(tmp_path, kind, mmap):
    """Load, delete and add must equal the same without saving, to the last byte."""
    index = with_deletes(kind)
    index.save(tmp_path / "idx")
    saved = {f.name: f.read_bytes() for f in (tmp_path / "idx").iterdir()}
    header = json.loads(saved[HEADER])
    assert (header["version"], header["count"], header["rows"]) == (3, len(LEFT), N)
    loaded = load(index, tmp_path / "idx", mmap=mmap)
    for each in (index, loaded):
        each.delete(IDS[LEFT[:30]], auto_compact=False)
        each.add(IDS[GONE[:50]], X[GONE[:50]])
    assert {f.name: f.read_bytes() for f in (tmp_path / "idx").iterdir()} == saved  # mapped or not
    for name, each in (("a", index), ("b", loaded)):
        each.save(tmp_path / name)
    a, b = ({f.name: f.read_bytes() for f in (tmp_path / n).iterdir()} for n in "ab")
    assert a == b


@pytest.mark.parametrize("kind", KINDS)
def test_a_deleted_vectors_numbers_stay_in_the_files_until_compact(tmp_path, kind):
    """What DESIGN.md and Index.delete warn about. If this is ever changed, change them too."""
    index = built(kind)
    secret = X[GONE[0]].tobytes()
    index.delete(IDS[GONE[:1]])
    index.save(tmp_path / "idx")
    assert secret in (tmp_path / "idx" / "vectors.npy").read_bytes()
    index.compact()
    index.save(tmp_path / "idx")
    assert secret not in (tmp_path / "idx" / "vectors.npy").read_bytes()


@pytest.mark.parametrize("kind", KINDS)
def test_version_1_files_still_load(tmp_path, kind):
    """Version 1 had the same files, no `rows` in the header and no tombstones."""
    index = built(kind)
    index.save(tmp_path / "idx")
    header = json.loads((tmp_path / "idx" / HEADER).read_text())
    del header["rows"]
    (tmp_path / "idx" / HEADER).write_text(json.dumps(header | {"version": 1}))
    loaded = load(index, tmp_path / "idx")
    assert_same(loaded.search_batch(QUERIES, 10), index.search_batch(QUERIES, 10))
    loaded.delete(IDS[GONE])
    loaded.save(tmp_path / "idx")
    assert json.loads((tmp_path / "idx" / HEADER).read_text())["version"] == 3


def test_files_that_disagree_about_what_is_deleted(tmp_path):
    folder = tmp_path / "idx"

    def damage(name, row, value, message, cls):
        array = np.load(folder / f"{name}.npy")
        array[row] = value
        np.save(folder / f"{name}.npy", array)
        with pytest.raises(IndexFileError, match=message):
            cls.load(folder)

    live, dead = int(LEFT[0]), int(GONE[0])
    for kind, name, row, value, message in (
        ("flat", "ids", dead, 9_999_999, "live ids, expected"),
        ("flat", "ids", live, -1, "live ids, expected"),
        ("ivf", "labels", live, -1, "do not agree"),
        ("ivf", "labels", dead, 0, "do not agree"),
        ("hnsw, python", "links0", (live, 0), dead, "from or to a deleted node"),
        ("hnsw, python", "levels", dead, 0, "do not agree"),
    ):
        index = with_deletes(kind)
        index.save(folder)
        damage(name, row, value, message, type(index))


# --- the graph class and the facade ---------------------------------------------------------------


def test_removing_a_node_closes_the_gap_in_the_upper_rows():
    graph = LayeredGraph(2, capacity=4)
    for level in (0, 2, 1, 2):
        graph.add_node(level)
    graph.set_neighbors(3, 1, [2])
    graph.set_neighbors(3, 2, [])
    graph.set_neighbors(2, 1, [3])
    assert graph.linking_to(np.array([False, False, True, False]), 1).tolist() == [3]
    graph.remove_nodes(np.array([1]))  # the entry point; nobody links to it
    assert graph.levels.tolist() == [0, -1, 1, 2]
    assert (graph.entry_point, graph.max_level) == (3, 2)
    assert graph.neighbors(3, 1).tolist() == [2] and graph.neighbors(2, 1).tolist() == [3]
    assert graph.layer_sizes().tolist() == [3, 2, 1] and graph.nodes_on(0).tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="does not live on layer 0"):
        graph.set_neighbors(0, 0, [1])
    graph.compact(np.array([0, 2, 3]))
    assert graph.levels.tolist() == [0, 1, 2] and graph.entry_point == 2
    assert graph.neighbors(2, 1).tolist() == [1] and graph.neighbors(1, 1).tolist() == [2]
    assert graph.add_node(1) == 3 and graph.neighbors(3, 1).tolist() == []


def test_the_facade_deletes_one_or_many():
    engine = VectorForge(built("flat"))
    engine.delete(int(IDS[0]))
    engine.delete(IDS[1:3])
    assert len(engine) == N - 3
    assert IDS[0] not in [hit.id for hit in engine.search(X[0], N)]
    assert len(engine.search(X[0], N)) == N - 3  # no padding shown
    engine.compact()
    assert engine.index.dead_fraction == 0
    with pytest.raises(ValueError, match="not in the store"):
        engine.delete(int(IDS[0]))
