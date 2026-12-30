"""Tests for the VectorForge engine (the facade over an index)."""

import numpy as np
import pytest

from vectorforge.engine import INDEXES, Hit, VectorForge, check_settings
from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.indexes.flat import FlatIndex

# The paper example from step 9: five 2-D points with ids 10-14.
IDS = [10, 11, 12, 13, 14]
POINTS = [[0, 0], [1, 0], [0, 2], [3, 3], [-1, -1]]


def paper_engine(metric: str = "l2") -> VectorForge:
    engine = VectorForge.create(2, metric)
    engine.insert(IDS, POINTS)
    return engine


def test_paper_example_by_hand():
    # q = (1, 1): squared distances 2, 1, 2, 8, 8 (ids 10..14); ties go to the lower id.
    assert paper_engine().search([1, 1], k=3) == [Hit(11, 1.0), Hit(10, 2.0), Hit(12, 2.0)]


def test_padding_is_trimmed():
    """The index pads k=7 to 7 results with (-1, +inf); the engine returns the 5 real ones."""
    hits = paper_engine().search([1, 1], k=7)
    assert [hit.id for hit in hits] == [11, 10, 12, 13, 14]
    assert all(np.isfinite(hit.distance) for hit in hits)


def test_empty_collection_returns_no_hits():
    assert VectorForge.create(3).search([0, 0, 0], k=5) == []


def test_hits_are_plain_python_numbers():
    hit = paper_engine().search([1, 1], k=1)[0]
    assert type(hit.id) is int
    assert type(hit.distance) is float
    vector_id, distance = hit  # a Hit unpacks like a tuple
    assert (vector_id, distance) == (11, 1.0)


def test_single_and_batch_inserts_give_the_same_collection():
    one_by_one = VectorForge.create(2)
    for vector_id, point in zip(IDS, POINTS, strict=True):
        one_by_one.insert(vector_id, point)
    assert len(one_by_one) == 5
    for query in ([1, 1], [-2, 0.5]):
        assert one_by_one.search(query, k=5) == paper_engine().search(query, k=5)


@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_matches_the_index_it_wraps(metric):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 16), dtype=np.float32)
    ids = rng.permutation(10_000)[:500]  # ids that are not row numbers
    query = rng.standard_normal(16, dtype=np.float32)

    engine = VectorForge.create(16, metric)
    engine.insert(ids, X)
    index = FlatIndex(16, metric)
    index.build(ids, X)

    want_ids, want_dists = index.search(query, 10)
    hits = engine.search(query, 10)
    assert [hit.id for hit in hits] == want_ids.tolist()
    np.testing.assert_array_equal([hit.distance for hit in hits], want_dists)


def test_create_uses_the_named_index():
    engine = VectorForge.create(4, "cosine", index="flat")
    assert isinstance(engine.index, FlatIndex)
    assert (engine.dim, engine.metric, len(engine)) == (4, "cosine", 0)
    assert repr(engine) == "VectorForge(FlatIndex, dim=4, metric='cosine', size=0)"


def test_registry_holds_index_classes():
    assert all(issubclass(cls, Index) for cls in INDEXES.values())


def test_unknown_index_name_lists_the_choices():
    with pytest.raises(ValueError, match="unknown index 'nope'.*flat, hnsw, ivf"):
        VectorForge.create(4, index="nope")


def test_unknown_metric_is_rejected():
    with pytest.raises(ValueError, match="unknown metric"):
        VectorForge.create(4, "manhattan")


def test_bad_batch_changes_nothing():
    engine = paper_engine()
    with pytest.raises(ValueError, match="already in the store"):
        engine.insert([20, 11], [[5, 5], [6, 6]])  # id 11 is taken, so 20 must not go in
    assert len(engine) == 5


def test_wrong_dimension_is_rejected():
    engine = paper_engine()
    with pytest.raises(ValueError, match="shape"):
        engine.insert(20, [1, 2, 3])
    with pytest.raises(ValueError, match="dimension"):
        engine.search([1, 2, 3], k=1)


# --- settings and building another index ---------------------------------------------------

RNG = np.random.default_rng(3)
X = RNG.standard_normal((300, 16), dtype=np.float32)
QUERIES = RNG.standard_normal((5, 16), dtype=np.float32)


def filled(metric: str = "l2") -> VectorForge:
    """300 vectors with ids 1000, 1001, ... and their parity as metadata."""
    engine = VectorForge.create(16, metric)
    engine.insert(np.arange(1000, 1300), X, [{"odd": bool(i % 2)} for i in range(300)])
    return engine


@pytest.mark.parametrize("name", INDEXES)
def test_build_gives_what_the_index_built_directly_gives(name):
    engine = filled()
    engine.build(name)
    index = INDEXES[name](16)
    index.build(np.arange(1000, 1300), X)
    assert type(engine.index) is type(index)
    for query in QUERIES:
        ids, dists = index.search(query, 10)
        want = zip(ids.tolist(), dists.tolist(), strict=True)
        assert engine.search(query, 10) == [hit for hit in want if hit[0] != MISSING_ID]


def test_build_for_cosine_starts_from_the_normalised_vectors():
    """The store has unit vectors for cosine. Normalising them again changes the last digit at most."""
    engine, exact = filled("cosine"), filled("cosine")
    engine.build("flat")
    for query in QUERIES:
        got, want = engine.search(query, 10), exact.search(query, 10)
        assert [hit.id for hit in got] == [hit.id for hit in want]
        np.testing.assert_allclose([h.distance for h in got], [h.distance for h in want], atol=1e-6)


@pytest.mark.parametrize("name", INDEXES)
def test_build_keeps_metadata_and_leaves_out_deleted_vectors(name):
    engine = filled()
    engine.search(QUERIES[0], where={"odd": True})  # keeps a filter, which the new index must not use
    engine.delete(np.arange(1000, 1020))
    engine.build(name)
    assert len(engine) == 280 and engine.info()["deleted"] == 0
    assert engine.metadata(1021) == {"odd": True}
    hits = engine.search(QUERIES[0], 300, where={"odd": True})
    assert len(hits) > 0 and all(hit.id % 2 == 1 and hit.id >= 1020 for hit in hits)


@pytest.mark.parametrize(
    ("name", "settings"),
    [("flat", {"storage": "int8"}), ("pq", {}), ("ivfpq", {}), ("ivfpq", {"storage": "none"})],
)
def test_nothing_is_built_from_rounded_vectors(name, settings):
    engine = filled()
    engine.build(name, **settings)
    with pytest.raises(ValueError, match="exact vectors are gone"):
        engine.build("flat")


def test_ivfpq_with_float32_vectors_can_be_built_again():
    engine = filled()
    engine.build("ivfpq", storage="float32")
    engine.build("flat")
    assert engine.search(QUERIES[0], 10) == filled().search(QUERIES[0], 10)


@pytest.mark.parametrize(
    ("name", "settings", "message"),
    [
        ("tree", {}, "choose one of"),
        ("hnsw", {"nlist": 3}, "it has: m, ef_construction"),
        ("hnsw", {"compiled": True}, "no setting 'compiled'"),
        ("ivf", {"nlist": 301}, "at least 301 vectors"),
        ("hnsw", {"ef_search": 10**30}, "too large"),
        ("lsh", {"seed": "abc"}, "seed must be"),
        ("ivf", {"seed": -1}, "seed must be"),
        ("hnsw", {"n_threads": 2}, "one thread"),
        ("ivf", {"n_threads": 0}, "n_threads"),
    ],
)
def test_a_build_that_fails_keeps_the_old_index(name, settings, message):
    engine = filled()
    index = engine.index
    with pytest.raises(ValueError, match=message):
        engine.build(name, **settings)
    assert engine.index is index
    assert len(engine.search(QUERIES[0], 10)) == 10


def test_rebuilt_leaves_the_old_collection_as_it_was():
    """What a server needs: searches go on with the old one while the new one is made."""
    old = filled()
    index, before = old.index, old.search(QUERIES[0], 5)
    new = old.rebuilt("hnsw", m=8)
    assert old.index is index and old.search(QUERIES[0], 5) == before
    assert (new.info()["index"], new.info()["settings"]["m"]) == ("hnsw", 8)
    assert new.metadata(before[0].id) == old.metadata(before[0].id) != {}


def test_check_settings_knows_the_names_that_belong_to_the_arguments():
    """create(dim, metric, index) and build(index, n_threads) would take these for themselves."""
    check_settings("hnsw", {"m": 8})
    for name in ("dim", "metric", "index", "n_threads", "self", "compiled"):
        with pytest.raises(ValueError, match=f"no setting '{name}'"):
            check_settings("hnsw", {name: 1})


def test_build_with_several_threads_gives_the_same_index():
    one, two = filled(), filled()
    one.build("ivf", nlist=8)
    two.build("ivf", nlist=8, n_threads=2)
    for query in QUERIES:
        assert one.search(query, 10) == two.search(query, 10)


def test_an_empty_collection_cannot_be_built():
    with pytest.raises(ValueError, match="empty"):
        VectorForge.create(16).build("hnsw")


def test_create_passes_settings_on():
    engine = VectorForge.create(16, "l2", "hnsw", m=8, storage="float32")
    assert engine.info()["settings"]["m"] == 8
    with pytest.raises(ValueError, match="no setting 'm'"):
        VectorForge.create(16, index="flat", m=8)


def test_set_search():
    engine = filled()
    engine.build("ivfpq", nlist=8)
    engine.set_search(nprobe=3, rerank=20)
    assert engine.index.nprobe == 3 and engine.index.rerank == 20
    with pytest.raises(ValueError, match="it has: nprobe, rerank"):
        engine.set_search(nprobe=5, ef_search=9)
    assert engine.index.nprobe == 3  # names are checked first
    with pytest.raises(ValueError, match="no search setting"):
        engine.set_search(nlist=9)  # a setting, but one that needs a build


def test_next_id():
    engine = VectorForge.create(2)
    assert engine.next_id == 0
    engine.insert([5, 3], [[0, 0], [1, 1]])
    assert engine.next_id == 6
    engine.delete([5])
    assert engine.next_id == 4
    engine.delete([3])
    assert engine.next_id == 0


def test_a_huge_k_takes_no_memory_and_a_wrong_one_is_refused():
    assert len(paper_engine().search([1, 1], k=10**18)) == 5
    assert VectorForge.create(2).search([1, 1], k=10**18) == []
    assert paper_engine().search([1, 1], k=0) == []
    for engine in (paper_engine(), VectorForge.create(2)):
        for k in (-1, 2.5, True):
            with pytest.raises(ValueError, match="non-negative integer"):
                engine.search([1, 1], k=k)


@pytest.mark.parametrize("name", INDEXES)
def test_a_query_with_nan_or_infinity_is_refused(name):
    engine = filled()
    engine.build(name)
    for bad in (np.nan, np.inf):
        query = QUERIES[0].copy()
        query[3] = bad
        with pytest.raises(ValueError, match="NaN or infinity"):
            engine.search(query, 5)
