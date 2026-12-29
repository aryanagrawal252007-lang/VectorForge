"""Filtered search: only vectors that pass come back, k of them whenever k pass, and the results are
those of an index that holds nothing else."""

import json

import numpy as np
import pytest

from vectorforge.datasets import gaussian_mixture
from vectorforge.engine import Hit, VectorForge
from vectorforge.evaluation import recall_at_k
from vectorforge.indexes import hnsw as hnsw_module
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex, search_layer
from vectorforge.indexes.hnsw_graph import LayeredGraph
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.ivf_pq import IVFPQIndex
from vectorforge.indexes.lsh import LSHIndex
from vectorforge.persistence import HEADER, IndexFileError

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
    "flat": lambda metric="l2", dim=DIM: FlatIndex(dim, metric),
    "ivf": lambda metric="l2", dim=DIM: IVFIndex(dim, metric, nlist=CELLS, nprobe=CELLS),
    "ivfpq": lambda metric="l2", dim=DIM: IVFPQIndex(  # re-ranks all candidates, so exact too
        dim, metric, CELLS, CELLS, m=1, rerank=2_000, storage="float32"
    ),
    "lsh": lambda metric="l2", dim=DIM: LSHIndex(dim, metric, n_tables=3, n_bits=1, n_probes=2),
} | {
    f"hnsw, {'compiled' if c else 'python'}": lambda metric="l2", dim=DIM, c=c: HNSWIndex(
        dim, metric, m=16, ef_construction=60, ef_search=500, compiled=c
    )
    for c in COMPILED
}

rng = np.random.default_rng(0)
X = rng.standard_normal((N, DIM), dtype=np.float32)
IDS = rng.permutation(10_000)[:N]  # ids that are not row numbers
QUERIES = rng.standard_normal((20, DIM), dtype=np.float32)
ORDER = rng.permutation(N)
DEAD, LIVE = ORDER[:50], ORDER[50:]


@pytest.fixture(params=["walk", "default"])
def switch(request, monkeypatch):
    """HNSW with its usual switch to brute force, which small tests nearly always reach, and
    without it, so that the walk is tested too."""
    if request.param == "walk":
        monkeypatch.setattr(hnsw_module, "_SCAN_SWITCH", 0)


def built(kind, metric="l2"):
    index = KINDS[kind](metric)
    index.build(IDS, X)
    return index


def exact(rows, metric="l2", k=10):
    fresh = FlatIndex(DIM, metric)
    fresh.build(IDS[rows], X[rows])
    return fresh.search_batch(QUERIES, k)


# --- the results ------------------------------------------------------------------------------------


@pytest.mark.usefixtures("switch")
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_same_as_an_index_of_only_what_passes(kind, metric):
    """For 0 to all live vectors passing, with dead rows around, one query or many at a time."""
    index = built(kind, metric)
    index.delete(IDS[DEAD], auto_compact=False)
    for passing in (0, 1, 3, 10, 60, 200, 349, 350):
        rows = np.sort(LIVE[:passing])
        allowed = index.allow(IDS[rows])
        want_ids, want_dists = exact(rows, metric)
        ids, dists = index.search_batch(QUERIES, 10, allowed=allowed)
        np.testing.assert_array_equal(ids, want_ids)
        np.testing.assert_allclose(dists, want_dists, atol=1e-5)
        for query, one_ids, one_dists in zip(QUERIES[:4], want_ids, want_dists, strict=False):
            ids, dists = index.search(query, 10, allowed=allowed)
            np.testing.assert_array_equal(ids, one_ids)
            np.testing.assert_allclose(dists, one_dists, atol=1e-5)


@pytest.mark.usefixtures("switch")
@pytest.mark.parametrize("kind", KINDS)
def test_always_k_results_that_pass(kind):
    """With settings as in real use, and filters that have to do with the position: whole clusters
    pass or do not, so many queries have nothing near them that passes."""
    draw = np.random.default_rng(1)
    centres = draw.standard_normal((20, DIM), dtype=np.float32)
    vectors, cluster = gaussian_mixture(1_200, centres, 0.3, draw)
    queries, _ = gaussian_mixture(40, centres, 0.3, draw)
    index = KINDS[kind]() if kind != "lsh" else LSHIndex(DIM, n_tables=2, n_bits=9, n_probes=1)
    index.build(np.arange(1_200), vectors)
    if isinstance(index, IVFIndex):
        index.nprobe = 1
    if isinstance(index, HNSWIndex):
        index.ef_search = 10
    for count in (1, 4, 19):
        passing = np.flatnonzero(cluster < count)
        ids, dists = index.search_batch(queries, 10, allowed=index.allow(passing))
        assert np.isin(ids, passing).all()
        assert (np.diff(dists, axis=1) >= 0).all()
        assert all(len(set(row)) == 10 for row in ids.tolist())
    few = [5, 700, 1_100]
    ids, dists = index.search_batch(queries, 10, allowed=index.allow(few))
    assert np.sort(ids[:, :3]).tolist() == [few] * 40
    assert (ids[:, 3:] == -1).all() and np.isinf(dists[:, 3:]).all()


@pytest.mark.usefixtures("switch")
@pytest.mark.parametrize("kind", KINDS)
def test_fewer_pass_than_asked_for_in_a_tiny_index(kind):
    """5 of 10 pass and k is 8: the places left over are padding, not vectors that do not pass."""
    index = KINDS[kind]()
    index.build(np.arange(10), X[:10])
    for query in QUERIES[:3]:
        ids, dists = index.search(query, 8, allowed=index.allow([1, 3, 5, 7, 9]))
        assert sorted(ids[:5].tolist()) == [1, 3, 5, 7, 9]
        assert ids[5:].tolist() == [-1] * 3 and np.isinf(dists[5:]).all()


@pytest.mark.parametrize("kind", KINDS)
def test_the_example_from_the_lesson(kind):
    """Blue at 3, 5 and 6, query at 0: the two nearest of all are red, so filtering afterwards
    would leave nothing."""
    small = {
        "ivf": lambda dim: IVFIndex(dim, nlist=2, nprobe=1),
        "ivfpq": lambda dim: IVFPQIndex(dim, nlist=2, nprobe=1, m=1, storage="float32"),
    }
    engine = VectorForge((KINDS | small)[kind](dim=1))
    if kind in small:
        engine.index.build([90, 91], [[1], [6]])  # it needs vectors to train its cells
    colours = ["red", "red", "blue", "red", "blue", "blue"]
    engine.insert(range(1, 7), [[x] for x in range(1, 7)], [{"colour": c} for c in colours])
    assert engine.search([0], 2, where={"colour": "blue"}) == [Hit(3, 9.0), Hit(5, 25.0)]


# --- brute force ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("passing", [20, 90, 110, 300])
def test_both_ways_of_leaving_rows_out_agree(passing):
    """One query copies the rows that pass below 25%, and scores all of them above; 20 queries
    share one copy."""
    index = built("flat")
    allowed = index.allow(IDS[LIVE[:passing]])
    ids, dists = index.search_batch(QUERIES, 10, allowed=allowed)
    for i, query in enumerate(QUERIES):
        one_ids, one_dists = index.search(query, 10, allowed=allowed)
        np.testing.assert_array_equal(one_ids, ids[i])
        np.testing.assert_allclose(one_dists, dists[i], atol=1e-5)
    parts = index.search_batch(QUERIES, 10, allowed=allowed, chunk_size=3)
    np.testing.assert_array_equal(parts[0], ids)


def test_a_real_distance_can_be_infinite():
    """Finite but huge numbers overflow to +inf. That is no reason to take a vector for padding."""
    index = FlatIndex(2)
    index.build([1, 2, 3], np.array([[0, 0], [3e38, 3e38], [1, 0]], dtype=np.float32))
    with np.errstate(over="ignore", invalid="ignore"):
        ids, _ = index.search([1.0, 0.0], 3, allowed=index.allow([1, 2, 3]))
        assert sorted(ids.tolist()) == [1, 2, 3]


# --- IVF ----------------------------------------------------------------------------------------------------


def test_ivf_opens_more_cells_until_it_has_scanned_enough():
    """Four groups of 20 on a line. One in ten passes, except at x = 0, where nothing does. With
    nprobe = 1, a search without a filter scans 20 vectors."""
    points = np.random.default_rng(1).normal(0, 0.1, (80, 2)).astype(np.float32)
    points[:, 0] += np.repeat([0, 10, 20, 30], 20)
    index = IVFIndex(2, nlist=4, nprobe=1)
    index.build(np.arange(80), points)
    passing = [i for i in range(20, 80) if i % 10 == 0]  # two in each of the other groups
    allowed = index.allow(passing)
    assert sorted(allowed.lists.order.tolist()) == passing
    assert len(allowed.lists.empty) == 1
    ids, _ = index.search([0, 0], 3, allowed=allowed)
    assert ids.tolist()[:2] in ([20, 30], [30, 20]) and ids[2] in (40, 50)  # from two cells

    half = index.allow(np.arange(0, 80, 2))  # 10 per cell: two cells hold the 20 it wants
    probed = index._probe_until(np.zeros((1, 2), dtype=np.float32), 1, half.lists, 20)
    assert [index._store.row_to_id[half.lists.order[half.lists.offsets[c]]] for c in probed[0]] == [0, 20]


def test_ivf_opens_cells_until_it_has_k():
    """70 cells for 200 vectors: 3 vectors per cell on average, and k is 10."""
    index = IVFIndex(DIM, nlist=70, nprobe=1)
    index.build(np.arange(200), X[:200])
    ids, _ = index.search_batch(QUERIES, 10, allowed=index.allow(np.arange(0, 200, 2)))
    assert (ids >= 0).all() and (ids % 2 == 0).all()


@pytest.mark.parametrize("share", [0.5, 0.2, 0.05, 0.01])
def test_ivf_recall_with_a_filter_is_not_lower(share):
    draw = np.random.default_rng(4)
    vectors = draw.standard_normal((5_000, 16), dtype=np.float32)
    queries = draw.standard_normal((100, 16), dtype=np.float32)
    index, flat = IVFIndex(16, nlist=70, nprobe=8), FlatIndex(16)
    index.build(np.arange(5_000), vectors)
    flat.build(np.arange(5_000), vectors)
    passing = draw.permutation(5_000)[: int(share * 5_000)]
    without = recall_at_k(index.search_batch(queries, 10)[0], flat.search_batch(queries, 10)[0], 10)
    truth = flat.search_batch(queries, 10, allowed=flat.allow(passing))[0]
    found = index.search_batch(queries, 10, allowed=index.allow(passing))[0]
    assert recall_at_k(found, truth, 10) > without


# --- HNSW ---------------------------------------------------------------------------------------------------


def test_the_walk_uses_nodes_that_do_not_pass_as_roads():
    """A chain 0 - 1 - ... - 9, entered at 9, the query at 0. Only 2 and 7 pass."""
    graph = LayeredGraph(2)
    for _ in range(10):
        graph.add_node(0)
    for node in range(10):
        graph.set_neighbors(node, 0, [n for n in (node - 1, node + 1) if 0 <= n < 10])
    allowed = np.isin(np.arange(10), [2, 7])
    walk = lambda ef: search_layer(graph, lambda ids: ids.astype(float), [9], ef, 0, allowed=allowed)
    assert walk(1)[0].tolist() == [2]
    assert walk(2)[0].tolist() == [2, 7]
    assert walk(5)[0].tolist() == [2, 7]  # fewer pass than asked for: it walks everywhere
    nothing = search_layer(graph, lambda ids: ids.astype(float), [9], 3, 0, allowed=np.zeros(10, bool))
    assert len(nothing[0]) == 0


@pytest.mark.skipif(True not in COMPILED, reason="needs Numba")
@pytest.mark.parametrize("metric", METRICS)
def test_compiled_and_python_walks_find_the_same(metric, monkeypatch):
    monkeypatch.setattr(hnsw_module, "_SCAN_SWITCH", 0)
    draw = np.random.default_rng(2)
    centres = draw.standard_normal((15, DIM), dtype=np.float32)
    vectors, cluster = gaussian_mixture(1_500, centres, 0.4, draw)
    queries, _ = gaussian_mixture(30, centres, 0.4, draw)
    python, compiled = (
        HNSWIndex(DIM, metric, m=6, ef_construction=30, ef_search=15, compiled=c) for c in (False, True)
    )
    for index in (python, compiled):
        index.build(np.arange(1_500), vectors)
        index.delete(np.arange(0, 1_500, 10), auto_compact=False)
    for passing in (np.arange(700), np.flatnonzero(cluster < 5), np.arange(1, 1_500, 40), [1, 2]):
        a = python.search_batch(queries, 10, allowed=python.allow(passing))
        b = compiled.search_batch(queries, 10, allowed=compiled.allow(passing))
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_allclose(a[1], b[1], atol=1e-5)


@pytest.mark.parametrize("compiled", COMPILED)
def test_where_hnsw_switches_to_brute_force(compiled, monkeypatch):
    """At m^2 = _SCAN_SWITCH x ef x N; ef = 20 and N = 400 give m = 189.7."""
    monkeypatch.setattr(hnsw_module, "_SCAN_SWITCH", 4.5)
    scans = []
    scan = hnsw_module.scan
    monkeypatch.setattr(hnsw_module, "scan", lambda *args: scans.append(1) or scan(*args))
    index = HNSWIndex(DIM, ef_search=20, compiled=compiled)
    index.build(IDS, X)
    for passing, wanted in ((189, 1), (190, 0), (400, 0)):
        scans.clear()
        index.search_batch(QUERIES, 5, allowed=index.allow(IDS[:passing]))
        assert len(scans) == wanted, passing
    scans.clear()
    index.search_batch(QUERIES, 5, allowed=index.allow(IDS[:200]), ef_search=30)  # m = 232 now
    assert len(scans) == 1


@pytest.mark.parametrize("compiled", COMPILED)
def test_brute_force_finishes_a_walk_that_cannot_reach_enough(compiled, monkeypatch):
    """Cut every link: a walk sees nothing but the entry point."""
    monkeypatch.setattr(hnsw_module, "_SCAN_SWITCH", 0)
    index = HNSWIndex(DIM, compiled=compiled)
    index.build(IDS, X)
    for node in range(N):
        index.graph.set_neighbors(node, 0, [])
    rows = np.sort(LIVE)
    ids, _ = index.search_batch(QUERIES, 10, allowed=index.allow(IDS[rows]))
    np.testing.assert_array_equal(ids, exact(rows)[0])


# --- the filter object -----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_a_filter_from_before_a_change_is_refused(kind):
    """Row numbers can mean other vectors after a change, so the answer could be wrong."""
    index, other = built(kind), built(kind)
    changes = {
        "add": lambda: index.add([20_000], X[:1]),
        "delete": lambda: index.delete(IDS[:1], auto_compact=False),
        "compact": index.compact,
        "build": lambda: index.build(IDS, X),
    }
    for name, change in changes.items():
        allowed = index.allow(IDS[5:9])
        assert index.accepts(allowed)
        change()
        assert not index.accepts(allowed), name
        with pytest.raises(ValueError, match="made after the last change"):
            index.search(X[0], 3, allowed=allowed)
    for wrong in (other.allow(IDS[:5]), IDS[:5], np.ones(N, dtype=bool), {"a": 1}):
        with pytest.raises(ValueError, match="this index's allow"):
            index.search_batch(QUERIES, 3, allowed=wrong)


@pytest.mark.parametrize("kind", KINDS)
def test_ids_that_are_not_stored_are_ignored(kind):
    index = built(kind)
    index.delete(IDS[:10], auto_compact=False)
    allowed = index.allow([-1, 99_999, IDS[3], IDS[20], IDS[20]])  # -1 marks the dead rows
    assert allowed.rows.tolist() == [20] and allowed.mask.sum() == 1
    assert index.search(X[0], 5, allowed=allowed)[0].tolist() == [IDS[20], -1, -1, -1, -1]
    for wrong in ([1.5], ["a"], [[1, 2]], 5):
        with pytest.raises(ValueError, match="1-D list of integers"):
            index.allow(wrong)


def test_an_empty_index_can_be_filtered():
    for kind in KINDS:
        index = KINDS[kind]()
        ids, dists = index.search(X[0], 3, allowed=index.allow([1, 2]))
        assert ids.tolist() == [-1] * 3 and np.isinf(dists).all()


# --- the engine: metadata ----------------------------------------------------------------------------------

RECORDS = [{"year": 2000 + i % 25, "open": bool(i % 2), "topic": f"t{i % 7}"} for i in range(N)]
WHERE = {"year": {"gte": 2010}, "open": True, "topic": {"in": ["t1", "t2", "t5"]}}
FITS = np.array([r["year"] >= 2010 and r["open"] and r["topic"] in ("t1", "t2", "t5") for r in RECORDS])


def engine_of(kind):
    engine = VectorForge(KINDS[kind]())
    if kind.startswith("ivf"):  # cells first; then the vectors go in with their metadata
        engine.index.build(IDS, X)
        engine.index.delete(IDS)
    engine.insert(IDS, X, RECORDS)
    return engine


def answers(engine, where=WHERE):
    return [[hit.id for hit in engine.search(query, 10, where=where)] for query in QUERIES]


@pytest.mark.parametrize("kind", KINDS)
def test_where_finds_what_fits(kind):
    engine = engine_of(kind)
    want = exact(np.flatnonzero(FITS))[0].tolist()
    assert answers(engine) == want
    assert answers(engine, {}) == answers(engine, None) == exact(np.arange(N))[0].tolist()
    assert engine.search(X[0], 5, where={"topic": "nothing"}) == []
    assert engine.metadata(int(IDS[3])) == RECORDS[3]
    with pytest.raises(ValueError, match="unknown comparison"):
        engine.search(X[0], 5, where={"year": {"after": 2010}})


@pytest.mark.parametrize("kind", KINDS)
def test_a_filter_is_made_once_until_something_changes(kind, monkeypatch):
    engine, made = engine_of(kind), []
    allow = engine.index.allow
    monkeypatch.setattr(engine.index, "allow", lambda ids: made.append(1) or allow(ids))
    nearest = lambda: engine.search(X[0], 1, where=WHERE)[0].id
    first = nearest()
    answers(engine)
    assert len(made) == 1
    for change, want in (
        (lambda: engine.insert(20_000, X[0], {"year": 2024, "open": True, "topic": "t1"}), 20_000),
        (lambda: engine.delete(20_000), first),
        (engine.compact, first),
        (lambda: engine.index.add([30_000], X[:1]), first),  # behind the engine's back
    ):
        made.clear()
        change()
        assert nearest() == nearest() == want
        assert len(made) == 1
    engine.search(X[0], 1, where={"n": 1})
    made.clear()
    engine.search(X[0], 1, where={"n": 1.0})  # the same number
    assert len(made) == 0
    engine.search(X[0], 1, where={"n": True})  # not the same
    assert len(made) == 1
    for i in range(20):
        engine.search(X[0], 1, where={"n": i})
    assert len(engine._filters) == 8


@pytest.mark.parametrize("kind", KINDS)
def test_insert_is_all_or_nothing(kind):
    engine = engine_of(kind)
    good_ids, good, records = [20_000, 20_001], X[:2], [{"a": 1}, {"a": 2}]
    nan = np.full((2, DIM), np.nan)
    before, bad_batches = answers(engine), [
        (good_ids, good, [{"a": 1}, {"a": None}]),  # the metadata is bad
        (good_ids, good, [{"a": 1}]),
        (good_ids, good, {"a": 1}),
        (good_ids, nan, records),  # the vectors are bad
        (good_ids, X[:2, :3], records),
        (good_ids, X[:3], records),
        ([20_000, int(IDS[0])], good, records),  # an id is taken
        ([20_000, 20_000], good, records),
        ([20_000, -1], good, records),
        ([20_000, 1.5], good, records),
        ([[20_000, 20_001]], good, records),
    ]  # fmt: skip
    for ids, vectors, metadata in bad_batches:
        with pytest.raises(ValueError):
            engine.insert(ids, vectors, metadata)
        assert len(engine) == N
        assert engine.metadata(20_000) == engine.metadata(20_001) == {}
        assert len(engine._metadata) == N
    assert answers(engine) == before
    engine.insert(good_ids, good, records)  # and the good batch still goes in
    assert [hit.id for hit in engine.search(X[0], 5, where={"a": {"gte": 1}})] == good_ids


def test_an_id_with_a_vector_but_no_metadata_cannot_get_a_second_one():
    engine = VectorForge.create(DIM)
    engine.insert(IDS[:3], X[:3])
    with pytest.raises(ValueError, match="already in the store"):
        engine.insert(int(IDS[0]), X[5], {"a": 1})
    assert engine.metadata(int(IDS[0])) == {}


@pytest.mark.parametrize("kind", KINDS)
def test_delete_is_all_or_nothing_and_erases_the_metadata(kind):
    engine = engine_of(kind)
    with pytest.raises(ValueError, match="not in the store"):
        engine.delete([int(IDS[0]), 77_777])
    assert engine.metadata(int(IDS[0])) == RECORDS[0]
    gone = IDS[FITS][:20]
    engine.delete(gone)
    assert not np.isin(np.concatenate(answers(engine)), gone).any()
    assert all(engine.metadata(int(i)) == {} for i in gone)
    engine.insert(int(gone[0]), X[0])  # the id is free again, and has no metadata now
    assert engine.metadata(int(gone[0])) == {}


# --- the engine: saving ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_metadata_is_saved_and_loaded_with_the_index(tmp_path, kind, mmap):
    engine = engine_of(kind)
    engine.delete(IDS[:30])
    engine.save(tmp_path / "idx")
    loaded = VectorForge.load(tmp_path / "idx", mmap=mmap)
    assert answers(loaded) == answers(engine)
    assert all(loaded.metadata(int(i)) == engine.metadata(int(i)) for i in IDS)
    loaded.insert(20_000, X[0], {"topic": "new"})  # and it can go on
    loaded.delete(int(IDS[50]))
    assert [hit.id for hit in loaded.search(X[0], 5, where={"topic": "new"})] == [20_000]
    loaded.save(tmp_path / "idx")
    assert answers(VectorForge.load(tmp_path / "idx")) == answers(loaded)


def test_no_metadata_no_file(tmp_path):
    engine = VectorForge.create(DIM)
    engine.insert(IDS, X)
    engine.save(tmp_path / "idx")
    assert "metadata" not in json.loads((tmp_path / "idx" / HEADER).read_text())["arrays"]
    assert VectorForge.load(tmp_path / "idx").metadata(int(IDS[0])) == {}


def test_deleted_metadata_is_in_no_file_even_before_compact(tmp_path):
    """Unlike the vector's numbers, which stay until compact()."""
    engine = VectorForge.create(DIM)
    engine.insert(IDS, X, [{"note": f"note-number-{i:03}"} for i in range(N)])
    engine.save(tmp_path / "idx")
    file = tmp_path / "idx" / "metadata.npy"
    assert b"note-number-007" in file.read_bytes()
    engine.delete(int(IDS[7]))
    engine.save(tmp_path / "idx")
    assert b"note-number-007" not in file.read_bytes()
    assert X[7].tobytes() in (tmp_path / "idx" / "vectors.npy").read_bytes()


def test_version_2_files_still_load(tmp_path):
    engine = VectorForge.create(DIM, index="hnsw")
    engine.insert(IDS, X)
    engine.save(tmp_path / "idx")
    header = json.loads((tmp_path / "idx" / HEADER).read_text())
    (tmp_path / "idx" / HEADER).write_text(json.dumps(header | {"version": 2}))
    assert answers(VectorForge.load(tmp_path / "idx"), None) == answers(engine, None)


def test_damaged_metadata_is_one_clear_error(tmp_path):
    path, file = tmp_path / "idx", tmp_path / "idx" / "metadata.npy"
    engine = VectorForge.create(DIM)
    engine.insert(IDS, X, RECORDS)
    engine.save(path)
    good = np.load(file)
    other = VectorForge.create(DIM)
    other.insert([123_456], X[:1], [{"a": 1}])
    for bad, message in (
        (good[: len(good) // 2], "damaged"),
        (np.zeros(5_000, dtype=np.uint8), "no SQLite database"),
        (good.astype(np.int64), "expected bytes"),
        (other._metadata.to_bytes(), "ids that are not in the index"),
    ):
        np.save(file, bad)
        with pytest.raises(IndexFileError, match=message):
            VectorForge.load(path)
    file.unlink()
    with pytest.raises(IndexFileError, match="missing"):
        VectorForge.load(path)
