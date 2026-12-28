"""Tests for the VectorForge engine (the facade over an index)."""

import numpy as np
import pytest

from vectorforge.engine import INDEXES, Hit, VectorForge
from vectorforge.indexes.base import Index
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
