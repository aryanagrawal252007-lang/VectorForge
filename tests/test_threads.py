"""Several threads: one batch split over them (n_threads), and many searches at the same time."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vectorforge.datasets import make_clustered
from vectorforge.engine import VectorForge
from vectorforge.indexes import hnsw_fast
from vectorforge.indexes import kmeans as kmeans_module
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.ivf_pq import IVFPQIndex
from vectorforge.indexes.kmeans import assign, kmeans, update_centroids
from vectorforge.indexes.lsh import LSHIndex
from vectorforge.indexes.pq import PQIndex
from vectorforge.threads import run_chunks

N, DIM = 2_000, 24
DATA = make_clustered(N, DIM, n_queries=150, seed=5)
KINDS = {
    "flat": lambda metric: FlatIndex(DIM, metric),
    "flat, int8": lambda metric: FlatIndex(DIM, metric, storage="int8"),
    "ivf": lambda metric: IVFIndex(DIM, metric, nlist=40, nprobe=4),
    "pq": lambda metric: PQIndex(DIM, metric, m=8, train_size=600),
    "ivfpq": lambda metric: IVFPQIndex(DIM, metric, nlist=40, nprobe=4, m=8, rerank=50),
    "ivfpq, none": lambda metric: IVFPQIndex(DIM, metric, 40, 4, m=8, storage="none"),
    "lsh": lambda metric: LSHIndex(DIM, metric, n_tables=6, n_bits=9, n_probes=3),
    "hnsw": lambda metric: HNSWIndex(DIM, metric, m=8, ef_construction=40, ef_search=30),
    "hnsw in Python": lambda metric: HNSWIndex(
        DIM, metric, m=4, ef_construction=10, ef_search=15, compiled=False
    ),
    "hnsw, int8": lambda metric: HNSWIndex(
        DIM, metric, m=8, ef_construction=40, ef_search=30, storage="int8"
    ),
}


def built(kind, metric="l2"):
    index, n = KINDS[kind](metric), 300 if kind == "hnsw in Python" else N
    index.build(np.arange(n), DATA.vectors[:n])
    return index


@pytest.fixture
def quick_switching():
    """Let Python change threads as often as it can, so that races show up."""
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(before)


def together(work, n_threads=8):
    """The results of work(0), work(1), ... on threads that all start at once. Raises their first
    error."""
    start = threading.Barrier(n_threads)

    def run(number):
        start.wait()
        return work(number)

    with ThreadPoolExecutor(n_threads) as pool:
        return list(pool.map(run, range(n_threads)))


# --- run_chunks ----------------------------------------------------------------------------


@pytest.mark.parametrize("n_threads", [1, 2, 3, 16])
def test_every_item_is_in_exactly_one_chunk(n_threads):
    chunks = []
    run_chunks(lambda start, stop: chunks.append((start, stop)), 10, 4, n_threads)
    assert sorted(chunks) == [(0, 4), (4, 8), (8, 10)]


def test_no_items_means_no_calls():
    run_chunks(lambda start, stop: pytest.fail("called"), 0, 4, 8)


def test_chunks_really_run_at_the_same_time():
    """Both wait for each other: with one thread after the other this would time out."""
    both = threading.Barrier(2, timeout=10)
    run_chunks(lambda start, stop: both.wait(), 2, 1, 2)


def test_an_error_in_a_chunk_is_raised_and_stops_the_rest():
    done = []

    def work(start, stop):
        if start == 0:
            raise RuntimeError("chunk 0 failed")
        time.sleep(0.001)
        done.append(start)

    with pytest.raises(RuntimeError, match="chunk 0 failed"):
        run_chunks(work, 1_000, 1, 2)
    assert len(done) < 500


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, None, "2"])
def test_bad_numbers_of_threads_are_refused(bad):
    with pytest.raises(ValueError, match="n_threads"):
        run_chunks(lambda start, stop: None, 1, 1, bad)
    with pytest.raises(ValueError, match="n_threads"):
        kmeans(DATA.vectors[:50], 3, n_threads=bad)
    for kind in KINDS:
        with pytest.raises(ValueError, match="n_threads"):
            built_once(kind).search_batch(DATA.queries, 5, n_threads=bad)
    with pytest.raises(ValueError, match="n_threads"):
        KINDS["ivf"]("l2").build(np.arange(N), DATA.vectors, n_threads=bad)


_BUILT = {}


def built_once(kind, metric="l2"):
    """For tests that only search."""
    if (kind, metric) not in _BUILT:
        _BUILT[kind, metric] = built(kind, metric)
    return _BUILT[kind, metric]


# --- one batch, several threads --------------------------------------------------------------


@pytest.mark.parametrize("share", [None, 0.6, 0.02])
@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_same_bits_for_every_number_of_threads(kind, metric, share):
    index = built_once(kind, metric)
    allowed = None
    if share is not None:
        passing = np.random.default_rng(1).random(len(index)) < share
        allowed = index.allow(np.flatnonzero(passing))
    ids, dists = index.search_batch(DATA.queries, 10, allowed=allowed)
    for n_threads in (2, 3, 4, 8):
        got = index.search_batch(DATA.queries, 10, allowed=allowed, n_threads=n_threads)
        assert got[0].tobytes() == ids.tobytes()
        assert got[1].tobytes() == dists.tobytes()


def test_brute_force_on_larger_vectors_gives_the_same_bits():
    """Here chunks of another size do change the last digit of some distances (on an Intel CPU)."""
    data = make_clustered(3_000, 128, n_queries=100, seed=6)
    index = FlatIndex(128)
    index.build(np.arange(3_000), data.vectors)
    one = index.search_batch(data.queries, 10)
    for n_threads in (2, 3, 8):
        got = index.search_batch(data.queries, 10, n_threads=n_threads)
        assert (got[0].tobytes(), got[1].tobytes()) == (one[0].tobytes(), one[1].tobytes())


@pytest.mark.parametrize("name", ["search_rows", "insert_node"])
def test_compiled_search_and_insert_give_the_gil_back(name):
    """If they did not, every answer would still be right. But searches on several threads would
    gain nothing, and searches during a build would take many times as long."""
    assert getattr(hnsw_fast, name).targetoptions["nogil"] is True


@pytest.mark.parametrize("storage", ["float32", "int8"])
def test_builds_and_searches_at_the_same_time_do_not_disturb_each_other(storage):
    """Compiled inserts of two indexes really run side by side, next to searches in a third."""

    def build(seed):
        index = HNSWIndex(DIM, m=8, ef_construction=40, seed=seed, storage=storage)
        index.build(np.arange(N), DATA.vectors)
        return {name: a.tobytes() for name, a in index.graph.saved_arrays().items()}

    alone, searched = [build(0), build(1)], built("hnsw")
    assert alone[0] != alone[1]
    expected = searched.search_batch(DATA.queries, 10)

    def work(i):
        if i < 2:
            return build(i)
        return [searched.search_batch(DATA.queries, 10) for _ in range(10)]

    first, second, *found = together(work, 4)
    assert [first, second] == alone
    for ids, dists in (pair for pairs in found for pair in pairs):
        assert (ids.tobytes(), dists.tobytes()) == (expected[0].tobytes(), expected[1].tobytes())


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("q", [0, 1, 31, 32, 33, 65])
def test_batches_around_the_size_of_a_chunk(kind, q):
    index = built_once(kind)
    ids, dists = index.search_batch(DATA.queries, 10)
    got = index.search_batch(DATA.queries[:q], 10, n_threads=8)
    assert got[0].shape == got[1].shape == (q, 10)
    np.testing.assert_array_equal(got[0], ids[:q])
    np.testing.assert_allclose(got[1], dists[:q], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_padding_and_deleted_vectors_with_threads(kind):
    index = built(kind)
    index.delete(np.arange(5, len(index)), auto_compact=False)
    one = index.search_batch(DATA.queries, 8)
    ids, dists = index.search_batch(DATA.queries, 8, n_threads=4)
    assert (ids.tobytes(), dists.tobytes()) == (one[0].tobytes(), one[1].tobytes())
    assert set(np.unique(ids)) <= {-1, 0, 1, 2, 3, 4}
    assert (ids[:, 5:] == -1).all()
    assert (np.isinf(dists) == (ids == -1)).all()
    if kind == "flat":  # the others may miss some of the five that are left
        assert (np.sort(ids[:, :5], axis=1) == [0, 1, 2, 3, 4]).all()


# --- k-means -----------------------------------------------------------------------------------


@pytest.mark.parametrize("sample_size", [None, 900])
def test_kmeans_gives_the_same_bits_for_every_number_of_threads(sample_size, monkeypatch):
    monkeypatch.setattr(kmeans_module, "CHUNK_ROWS", 64)  # 32 chunks, so that they do overlap
    one = kmeans(DATA.vectors, 30, sample_size=sample_size)
    for n_threads in (2, 3, 8):
        got = kmeans(DATA.vectors, 30, sample_size=sample_size, n_threads=n_threads)
        assert got.centroids.tobytes() == one.centroids.tobytes()
        assert got.labels.tobytes() == one.labels.tobytes()
        assert got.inertia_history == one.inertia_history  # floats, compared exactly
        assert (got.inertia, got.n_iter) == (one.inertia, one.n_iter)


def test_kmeans_adds_in_a_fixed_order_even_if_the_chunks_finish_in_another(monkeypatch):
    """Sums of floats depend on the order. Here later chunks finish first, and nothing changes."""
    monkeypatch.setattr(kmeans_module, "CHUNK_ROWS", 250)  # 8 chunks
    X = DATA.vectors * np.float32(1000)
    centroids = X[:30]
    labels, sq_dists = assign(X, centroids)
    finished, distances = [], kmeans_module.squared_euclidean

    def slow_at_first(rows, *args, **kwargs):
        d = distances(rows, *args, **kwargs)
        start = int(np.flatnonzero((X == rows[0]).all(axis=1))[0])
        time.sleep(0.05 * (1 - start / N))
        finished.append(start)
        return d

    monkeypatch.setattr(kmeans_module, "squared_euclidean", slow_at_first)
    got_labels, got_sq_dists = assign(X, centroids, n_threads=8)
    assert finished != sorted(finished)  # the test does what it says
    assert got_sq_dists.tobytes() == sq_dists.tobytes()
    assert got_sq_dists.sum(dtype=np.float64) == sq_dists.sum(dtype=np.float64)
    a = update_centroids(X, labels, sq_dists, 30)
    b = update_centroids(X, got_labels, got_sq_dists, 30)
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_ivf_has_the_same_cells_for_every_number_of_threads(metric):
    one, four = KINDS["ivf"](metric), KINDS["ivf"](metric)
    one.build(np.arange(N), DATA.vectors)
    four.build(np.arange(N), DATA.vectors, n_threads=4)
    assert one.centroids.tobytes() == four.centroids.tobytes()
    assert one._labels.tobytes() == four._labels.tobytes()


# --- many searches at the same time --------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_one_index_searched_by_many_threads_at_once(kind, quick_switching):
    """Every thread calls plain `search`. In HNSW they would share the visited marks if each walk
    did not borrow its own."""
    index = built(kind)  # a new one, so that the threads also meet at the very first search
    expected = built_once(kind).search_batch(DATA.queries, 10)[0]

    def search(number):
        for i in np.random.default_rng(number).permutation(len(DATA.queries)):
            np.testing.assert_array_equal(index.search(DATA.queries[i], 10)[0], expected[i])

    together(search)


def test_marks_are_used_again_and_never_shared():
    index = built("hnsw")
    assert len(index._marks) == 1  # building needs one set
    with index._borrow_marks() as a, index._borrow_marks() as b:
        assert a.marks is not b.marks
        assert index._marks == []
    assert len(index._marks) == 2
    index.search_batch(DATA.queries, 5)
    assert len(index._marks) == 2


def test_marks_come_back_after_an_error():
    index = built("hnsw")
    with pytest.raises(RuntimeError), index._borrow_marks():
        raise RuntimeError
    assert len(index._marks) == 1


@pytest.fixture(scope="module", params=["flat", "ivf", "hnsw", "lsh"])
def engine(request):
    """Vector i has {"rank": i, "even": ..., "group": ...}; more filters than the engine keeps."""
    engine = VectorForge(built_once(request.param))
    records = [{"rank": i, "even": i % 2 == 0, "group": f"g{i % 7}"} for i in range(N)]
    with engine._metadata.transaction():
        engine._metadata.add(np.arange(N), records)
    return engine


SAME_SQL = [{"rank": {"lt": m}} for m in range(100, 2_000, 100)]  # one SQL text, other numbers
OTHERS = [{"even": True}, {"group": "g3"}, {"even": False, "rank": {"gte": 700}}, None]


def test_filtered_searches_from_many_threads(engine, quick_switching):
    """Threads share the SQLite connection and the engine's kept filters. Without their locks
    this failed in three ways: wrong answers, errors from sqlite3, and "dictionary changed size"."""
    wheres = SAME_SQL + OTHERS
    expected = [engine.search(DATA.queries[0], 10, where=where) for where in wheres]

    def search(number):
        for i in np.random.default_rng(number).integers(len(wheres), size=60).tolist():
            assert engine.search(DATA.queries[0], 10, where=wheres[i]) == expected[i]

    together(search)
    assert len(engine._filters) <= 8


def test_sqlite_answers_many_threads_correctly(engine, quick_switching):
    store = engine._metadata

    def ask(number):
        for i in np.random.default_rng(number).integers(1, N, size=60).tolist():
            assert len(store.ids_where({"rank": {"lt": i}})) == i
            assert len(store) == N

    def read(number):
        for i in np.random.default_rng(number).integers(1, N, size=1_500).tolist():
            assert store.get(i) == {"even": i % 2 == 0, "group": f"g{i % 7}", "rank": i}

    together(ask)
    together(read)


def test_kept_filters_survive_many_threads(engine, quick_switching, monkeypatch):
    """The dict of kept filters alone: SQLite is replaced, so the threads meet there more often."""
    monkeypatch.setattr(engine._metadata, "ids_where", lambda where: np.arange(where["rank"]["lt"]))

    def use(number):
        for i in np.random.default_rng(number).integers(1, 40, size=1_500).tolist():
            assert len(engine._filter({"rank": {"lt": i}}).rows) == i

    together(use)
    assert len(engine._filters) == 8


def test_saving_while_others_search(engine, tmp_path):
    expected = engine.search(DATA.queries[0], 10, where=SAME_SQL[5])

    def work(number):
        if number == 0:
            engine.save(tmp_path / "saved")
            return
        for _ in range(40):
            assert engine.search(DATA.queries[0], 10, where=SAME_SQL[5]) == expected
            engine.search(DATA.queries[0], 10, where=SAME_SQL[number])

    together(work)
    loaded = VectorForge.load(tmp_path / "saved")
    assert loaded.search(DATA.queries[0], 10, where=SAME_SQL[5]) == expected
