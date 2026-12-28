"""LSHIndex: the codes follow the formula 1 - angle / pi, the tables hold what a simple version with
dicts holds, and multi-probe only ever adds vectors.

Deleting, filtering, saving and threads are tested for every index in their own files."""

import numpy as np
import pytest

from vectorforge.datasets import make_clustered
from vectorforge.engine import VectorForge
from vectorforge.evaluation import recall_at_k
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.lsh import (
    MAX_BITS,
    MAX_TABLES,
    LSHIndex,
    _Hasher,
    hit_probability,
)
from vectorforge.persistence import IndexFileError

METRICS = ["l2", "cosine", "dot"]
DATA = make_clustered(3_000, 24, n_clusters=30, n_queries=200, seed=3)
N, DIM = DATA.n, DATA.dim


def built(metric="l2", n=N, **settings):
    index = LSHIndex(DIM, metric, **settings)
    index.build(np.arange(n), DATA.vectors[:n])
    return index


def exact(vectors, queries, k=10, metric="l2"):
    flat = FlatIndex(vectors.shape[1], metric)
    flat.build(np.arange(len(vectors)), vectors)
    return flat.search_batch(queries, k)


def angles(queries, vectors):
    """(Q, N) in radians."""
    unit = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in (queries, vectors)]
    return np.arccos(np.clip(unit[0].astype(np.float64) @ unit[1].T, -1, 1))


# --- the hash ------------------------------------------------------------------------------


def test_the_example_from_the_lesson():
    """Planes (1, -1), (1, 2), (-2, 1). a and b are 8 degrees apart, c is far from both."""
    hasher = _Hasher(2, 1, 3, seed=0)
    hasher.planes = np.array([[1, -1], [1, 2], [-2, 1]], dtype=np.float32)
    distances = hasher.distances(np.array([[3, 1], [2, 1], [-1, 3]], dtype=np.float32))
    assert distances[:, 0].tolist() == [[2, 5, -5], [1, 4, -3], [-4, 5, 5]]
    assert hasher.keys(distances)[:, 0].tolist() == [0b011, 0b011, 0b110]  # first plane = lowest bit
    # b is closest to plane 1 (distance 1), then to plane 3 (distance 3): flip those bits first.
    assert hasher.probe_keys(distances[1:2], 3).tolist() == [[0b011, 0b010, 0b111]]


@pytest.mark.parametrize("dim", [2, 64])
@pytest.mark.parametrize("degrees", [0, 5, 30, 60, 90, 120, 150, 180])
def test_the_share_of_equal_bits_is_one_minus_angle_over_pi(degrees, dim):
    """The step's check, with 6,144 planes: the standard deviation is at most 0.0064."""
    draw = np.random.default_rng(degrees)
    a, other = draw.standard_normal((2, dim))
    a /= np.linalg.norm(a)
    other -= (other @ a) * a  # now at a right angle to a
    other /= np.linalg.norm(other)
    b = np.cos(np.radians(degrees)) * a + np.sin(np.radians(degrees)) * other
    # The lengths must not matter.
    pair = np.array([3 * a, 0.2 * b], dtype=np.float32)
    sides = _Hasher(dim, MAX_TABLES, MAX_BITS, seed=1).distances(pair) >= 0
    assert (sides[0] == sides[1]).mean() == pytest.approx(1 - degrees / 180, abs=0.025)


def test_planes_have_length_one():
    """Otherwise the bits of long planes would look sure and those of short ones unsure, and
    multi-probe would flip the wrong ones."""
    lengths = np.linalg.norm(LSHIndex(DIM)._hasher.planes, axis=1)
    np.testing.assert_allclose(lengths, 1, atol=1e-5)


def test_hit_probability():
    same_place, right_angle, opposite = 0, np.pi / 2, np.pi
    assert hit_probability([same_place, right_angle, opposite], 1, 1).tolist() == [1, 0.5, 0]
    assert hit_probability(right_angle, 8, 1) == pytest.approx(1 / 256)
    assert hit_probability(np.radians(8.13), 8, 4) == pytest.approx(0.991, abs=0.001)
    assert hit_probability(right_angle, 8, 4) == pytest.approx(0.0155, abs=0.0001)
    # Many neighbours: average the probabilities, not the angles.
    own_angles = hit_probability(np.radians([10, 60]), 16, 1)
    assert own_angles.mean() == pytest.approx(0.201, abs=0.001)
    assert hit_probability(np.radians(35), 16, 1) == pytest.approx(0.031, abs=0.001)


@pytest.mark.parametrize("n_bits, n_tables", [(6, 1), (6, 8), (10, 8), (14, 16)])
def test_the_formula_predicts_the_recall(n_bits, n_tables):
    """Every vector in a query's buckets is scored exactly, so a true neighbour is missed only if
    it is in none of them. Mean of 10 indexes, because the formula is an average over planes."""
    true, _ = exact(DATA.vectors, DATA.queries, metric="cosine")
    to_neighbours = np.take_along_axis(angles(DATA.queries, DATA.vectors), true, axis=1)
    recalls = []
    for seed in range(10):
        index = built("cosine", n_bits=n_bits, n_tables=n_tables, n_probes=1, seed=seed)
        recalls.append(recall_at_k(index.search_batch(DATA.queries, 10)[0], true, 10))
    expected = hit_probability(to_neighbours, n_bits, n_tables).mean()
    assert np.mean(recalls) == pytest.approx(expected, abs=0.04)


# --- the tables ------------------------------------------------------------------------------


def slow_candidates(index, vectors, query, n_probes):
    """The same search, written as in the lesson: one dict of lists per table."""
    planes = index._hasher.planes.astype(np.float64).reshape(index.n_tables, index.n_bits, DIM)
    centre, found = index._hasher.centre.astype(np.float64), set()
    for table in planes:
        buckets = {}
        for row, vector in vectors.items():
            code = tuple(float(r @ (vector - centre)) >= 0 for r in table)
            buckets.setdefault(code, []).append(row)
        distances = [float(r @ (query - centre)) for r in table]
        code = [d >= 0 for d in distances]
        found.update(buckets.get(tuple(code), []))
        for bit in sorted(range(len(code)), key=lambda j: abs(distances[j]))[: n_probes - 1]:
            flipped = code.copy()
            flipped[bit] = not flipped[bit]
            found.update(buckets.get(tuple(flipped), []))
    return sorted(found)


@pytest.mark.parametrize("metric", METRICS)
def test_the_same_vectors_as_a_simple_version_with_dicts(metric):
    """After a build, an add, a delete and a compact."""
    index = LSHIndex(DIM, metric, n_tables=3, n_bits=5)
    index.build(np.arange(150), DATA.vectors[:150])
    index.add(np.arange(150, 220), DATA.vectors[150:220])
    index.add([220], DATA.vectors[220:221])
    index.delete(np.arange(0, 220, 9), auto_compact=False)
    left = {i: DATA.vectors[i].astype(np.float64) for i in range(221) if i >= 220 or i % 9}
    for _ in range(2):
        for n_probes in (1, 3, 6):
            got = index.candidates(DATA.queries[:6], n_probes)
            for query, ids in zip(DATA.queries, got, strict=False):
                assert ids.tolist() == slow_candidates(index, left, query, n_probes)
        index.compact()


@pytest.mark.parametrize("metric", ["cosine", "dot"])
def test_adding_in_parts_gives_the_same_tables_as_building(metric):
    """In l2 the origin depends on what `build` was given, so there the codes differ."""
    whole, parts = built(metric, n=900), LSHIndex(DIM, metric)
    for start, stop in ((0, 1), (1, 400), (400, 400), (400, 900)):
        parts.add(np.arange(start, stop), DATA.vectors[start:stop])
    np.testing.assert_array_equal(whole._keys, parts._keys)
    np.testing.assert_array_equal(whole._rows, parts._rows)
    assert (np.diff(whole._keys.astype(np.int64)) >= 0).all()


def test_the_most_tables_and_bits_fit_into_a_key():
    index = built(n=50, n_tables=MAX_TABLES, n_bits=MAX_BITS)
    assert index._keys[-1] >> MAX_BITS == MAX_TABLES - 1
    ids, dists = index.search_batch(DATA.vectors[:50], 1)
    assert ids[:, 0].tolist() == list(range(50))
    np.testing.assert_allclose(dists, 0, atol=1e-3)


def test_nbytes_counts_eight_bytes_per_vector_and_table():
    index, flat = built(n_tables=10, n_bits=7), FlatIndex(DIM)
    flat.build(np.arange(N), DATA.vectors)
    assert index.nbytes - flat.nbytes == 8 * 10 * N + (10 * 7 + 1) * DIM * 4  # planes, centre


# --- searching --------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_every_stored_vector_is_in_its_own_buckets(metric):
    index = built(metric, n_tables=2, n_bits=14, n_probes=1)
    found = index.candidates(DATA.vectors)
    assert all(i in ids for i, ids in enumerate(found))


@pytest.mark.parametrize("metric", METRICS)
def test_results_are_the_best_of_the_candidates_with_exact_distances(metric):
    index = built(metric, n_tables=3, n_bits=14, n_probes=1)
    ids, dists = index.search_batch(DATA.queries, 10)
    order, all_dists = exact(DATA.vectors, DATA.queries, N, metric)
    some_padded = False
    for q, found in enumerate(index.candidates(DATA.queries)):
        in_buckets = np.isin(order[q], found)
        want = order[q][in_buckets][:10]
        assert ids[q, : len(want)].tolist() == want.tolist()
        np.testing.assert_allclose(
            dists[q, : len(want)], all_dists[q][in_buckets][:10], rtol=1e-4, atol=1e-4
        )
        assert (ids[q, len(want) :] == -1).all() and np.isinf(dists[q, len(want) :]).all()
        some_padded |= len(want) < 10
        one = index.search(DATA.queries[q], 10)[0]
        np.testing.assert_array_equal(one, ids[q])
    assert some_padded  # so the last lines did test something


def test_multi_probe_only_adds_vectors():
    index = built(n_tables=2, n_bits=9)
    before = [set()] * len(DATA.queries)
    for n_probes in range(1, 11):
        found = [set(ids.tolist()) for ids in index.candidates(DATA.queries, n_probes)]
        assert all(old <= new for old, new in zip(before, found, strict=True))
        assert sum(map(len, found)) > sum(map(len, before))
        before = found
    # 9 bits: its own bucket and 9 with one bit flipped. There are no more.
    assert [set(ids.tolist()) for ids in index.candidates(DATA.queries, 50)] == before


def test_multi_probe_finds_what_one_bucket_misses():
    true, _ = exact(DATA.vectors, DATA.queries)
    index = built(n_tables=4, n_bits=10, n_probes=1)
    one = recall_at_k(index.search_batch(DATA.queries, 10)[0], true, 10)
    index.n_probes = 6
    six = recall_at_k(index.search_batch(DATA.queries, 10)[0], true, 10)
    more = recall_at_k(index.search_batch(DATA.queries, 10, n_probes=11)[0], true, 10)
    assert one + 0.15 < six < more


def test_one_bit_and_both_buckets_is_brute_force():
    index = built(n_tables=1, n_bits=1, n_probes=2)
    ids, _ = index.search_batch(DATA.queries, 10)
    np.testing.assert_array_equal(ids, exact(DATA.vectors, DATA.queries)[0])


def test_the_origin_of_l2_moves_with_the_data():
    """Moving all points by 50 changes no l2 neighbour. Seen from 0, though, they then all lie in
    nearly the same direction: an index without a build finds everything, but scores everything."""
    moved, queries = DATA.vectors + 50, DATA.queries + 50
    true, _ = exact(DATA.vectors, DATA.queries)
    index, only_added = LSHIndex(DIM), LSHIndex(DIM)
    index.build(np.arange(N), moved)
    only_added.add(np.arange(N), moved)
    here = recall_at_k(built().search_batch(DATA.queries, 10)[0], true, 10)
    there = recall_at_k(index.search_batch(queries, 10)[0], true, 10)
    assert there == pytest.approx(here, abs=0.02)
    assert np.mean([len(ids) for ids in index.candidates(queries)]) < 0.2 * N
    assert np.mean([len(ids) for ids in only_added.candidates(queries)]) > 0.9 * N


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("metric", METRICS)
def test_the_mean_is_fixed_by_build(tmp_path, metric, mmap):
    """Queries, later inserts and the loaded index all use the mean of what was built, also when the
    vectors inserted later lie elsewhere. Only l2 has one: for cosine it would change the angles."""
    vectors = DATA.vectors + 5
    index = LSHIndex(DIM, metric)
    index.build(np.arange(1_000), vectors[:1_000])
    mean = vectors[:1_000].mean(axis=0) if metric == "l2" else np.zeros(DIM)
    np.testing.assert_allclose(index._hasher.centre, mean, rtol=1e-5)
    index.save(tmp_path / "idx")
    loaded = LSHIndex.load(tmp_path / "idx", mmap=mmap)
    for each in (index, loaded):
        each.add(np.arange(1_000, 1_800), vectors[1_000:1_800] + 3)
        each.add(np.arange(1_800, N), vectors[1_800:] - 1)
        np.testing.assert_allclose(each._hasher.centre, mean, rtol=1e-5)
    for name in ("planes", "centre"):
        np.testing.assert_array_equal(getattr(index._hasher, name), getattr(loaded._hasher, name))
    np.testing.assert_array_equal(index._keys, loaded._keys)
    np.testing.assert_array_equal(index._rows, loaded._rows)
    for n_probes in (1, 4):
        saved, never = (i.search_batch(DATA.queries + 5, 10, n_probes=n_probes) for i in (loaded, index))
        assert (saved[0].tobytes(), saved[1].tobytes()) == (never[0].tobytes(), never[1].tobytes())


def test_a_filter_always_gets_k_results():
    """One table with 14 bits finds few vectors, and hardly any that pass."""
    index = built(n_tables=1, n_bits=14)
    without = index.search_batch(DATA.queries, 10)[0]
    assert (without == -1).any()
    passing = np.arange(0, N, 7)
    ids, _ = index.search_batch(DATA.queries, 10, allowed=index.allow(passing))
    assert (ids % 7 == 0).all()  # -1 % 7 is 6: no padding either
    want, _ = exact(DATA.vectors[passing], DATA.queries)
    assert recall_at_k(ids, passing[want], 10) > 0.8


def test_the_engine_needs_no_build():
    engine = VectorForge.create(DIM, "cosine", index="lsh")
    assert engine.search(DATA.queries[0], 3) == []
    for start in range(0, 600, 200):
        rows = np.arange(start, start + 200)
        engine.insert(rows, DATA.vectors[rows], metadata=[{"even": i % 2 == 0} for i in rows.tolist()])
    assert engine.search(DATA.vectors[17], 1)[0].id == 17
    hits = engine.search(DATA.vectors[17], 5, where={"even": True})
    assert len(hits) == 5 and all(hit.id % 2 == 0 for hit in hits)


# --- settings and files --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "3", None])
@pytest.mark.parametrize("name", ["n_tables", "n_bits", "n_probes"])
def test_bad_settings_are_refused(name, bad):
    with pytest.raises(ValueError, match=name):
        LSHIndex(DIM, **{name: bad})


def test_limits_and_bad_searches():
    for name, limit in (("n_tables", MAX_TABLES), ("n_bits", MAX_BITS)):
        with pytest.raises(ValueError, match=f"{name} must be an integer from 1 to {limit}"):
            LSHIndex(DIM, **{name: limit + 1})
    index = built(n=20)
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError, match="n_probes"):
            index.n_probes = bad
        with pytest.raises(ValueError, match="n_probes"):
            index.search(DATA.queries[0], 3, n_probes=bad)
    for k in (-1, True, 2.0):
        with pytest.raises(ValueError, match="k must be"):
            index.search(DATA.queries[0], k)
    with pytest.raises(ValueError, match="use search_batch"):
        index.search(DATA.queries, 3)
    with pytest.raises(ValueError, match="queries must have shape"):
        index.search_batch(DATA.queries[:, :5], 3)
    assert index.search(DATA.queries[0], 0)[0].shape == (0,)
    assert index.search_batch(DATA.queries[:0], 3)[0].shape == (0, 3)


def test_a_failed_build_keeps_the_old_index():
    index = built(n=100)
    before = index.search_batch(DATA.queries, 5)
    with pytest.raises(ValueError, match="more than once"):
        index.build([1, 1], DATA.vectors[:2])
    after = index.search_batch(DATA.queries, 5)
    assert (before[0].tobytes(), before[1].tobytes()) == (after[0].tobytes(), after[1].tobytes())


def test_the_planes_come_from_the_file_and_not_from_the_seed(tmp_path):
    """Another NumPy version could draw other planes, and then no query would find its bucket."""
    index = LSHIndex(DIM, seed=1)
    index._hasher.planes = LSHIndex(DIM, seed=2)._hasher.planes
    index.build(np.arange(N), DATA.vectors)
    index.save(tmp_path / "idx")
    loaded = LSHIndex.load(tmp_path / "idx")
    np.testing.assert_array_equal(
        loaded.search_batch(DATA.queries, 10)[0], index.search_batch(DATA.queries, 10)[0]
    )


def test_damaged_files_are_refused(tmp_path):
    index = built(n=60)
    for name, change, message in (
        ("keys", lambda a: a + (np.uint32(1) << np.uint32(12)), "key of another table"),
        ("keys", lambda a: a[:, :-1], "keys.npy holds"),
        ("planes", lambda a: a[:-1], "planes.npy holds"),
        ("centre", lambda a: a.astype(np.float64), "centre.npy holds"),
    ):
        index.save(tmp_path / "idx")
        file = tmp_path / "idx" / f"{name}.npy"
        np.save(file, change(np.load(file)))
        with pytest.raises(IndexFileError, match=message):
            LSHIndex.load(tmp_path / "idx")
