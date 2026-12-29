"""Saving and loading: same results after a round trip, clear errors for damaged folders, and a
saved index that survives a save that fails or dies at any point."""

import json
import os
import pickle
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from vectorforge import persistence
from vectorforge.engine import INDEXES, VectorForge
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.ivf_pq import IVFPQIndex
from vectorforge.indexes.lsh import LSHIndex
from vectorforge.indexes.pq import PQIndex
from vectorforge.metrics import normalize
from vectorforge.persistence import HEADER, IndexFileError

METRICS = ["l2", "cosine", "dot"]
DIM, N = 12, 400

try:
    import numba  # noqa: F401
except ImportError:
    COMPILED = [False]
else:
    COMPILED = [False, True]

# name -> (make an empty index, load a saved one): HNSW once per version of its inner loops
KINDS = {
    "flat": (lambda metric: FlatIndex(DIM, metric), FlatIndex.load),
    "flat, int8": (lambda metric: FlatIndex(DIM, metric, storage="int8"), FlatIndex.load),
    "ivf": (lambda metric: IVFIndex(DIM, metric, nlist=9, nprobe=3, seed=5), IVFIndex.load),
    "pq": (lambda metric: PQIndex(DIM, metric, m=3, train_size=300, seed=5), PQIndex.load),
    "ivf, int8": (lambda metric: IVFIndex(DIM, metric, nlist=9, nprobe=3, storage="int8"), IVFIndex.load),
    "ivfpq": (lambda metric: IVFPQIndex(DIM, metric, 9, 3, m=3, rerank=20, seed=5), IVFPQIndex.load),
    "ivfpq, none": (lambda metric: IVFPQIndex(DIM, metric, 9, 3, m=3, storage="none"), IVFPQIndex.load),
    "lsh": (lambda metric: LSHIndex(DIM, metric, 4, 6, n_probes=2, seed=5), LSHIndex.load),
}
for _c in COMPILED:
    KINDS[f"hnsw, {'compiled' if _c else 'python'}"] = (
        lambda metric, c=_c: HNSWIndex(DIM, metric, m=4, ef_construction=20, seed=5, compiled=c),
        lambda path, mmap=False, c=_c: HNSWIndex.load(path, mmap=mmap, compiled=c),
    )

KINDS["hnsw, int8"] = (
    lambda metric: HNSWIndex(DIM, metric, m=4, ef_construction=20, seed=5, storage="int8"),
    HNSWIndex.load,
)

rng = np.random.default_rng(0)
X = rng.standard_normal((N, DIM), dtype=np.float32)
IDS = rng.permutation(10_000)[:N]  # ids that are not row numbers
QUERIES = rng.standard_normal((30, DIM), dtype=np.float32)


def built(kind, metric="l2", n=N):
    index = KINDS[kind][0](metric)
    index.build(IDS[:n], X[:n])
    return index


def assert_same_results(a, b, k=10):
    """Bit for bit: ids and distances."""
    for left, right in zip(a.search_batch(QUERIES, k), b.search_batch(QUERIES, k), strict=True):
        np.testing.assert_array_equal(left, right)


def contents(folder):
    """{file name: its bytes}: comparing two saved folders compares everything in two indexes."""
    return {file.name: file.read_bytes() for file in Path(folder).iterdir()}


def is_mapped(array):
    """Is this array's memory a file? Follows the chain of views down to whoever owns it."""
    while isinstance(array, np.ndarray):
        if isinstance(array, np.memmap):
            return True
        array = array.base
    return False


def edit_header(folder, **changes):
    header = json.loads((folder / HEADER).read_text())
    (folder / HEADER).write_text(json.dumps(header | changes))


# --- a round trip ----------------------------------------------------------------------------


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_a_loaded_index_gives_identical_results(tmp_path, kind, metric, mmap):
    index = built(kind, metric)
    index.save(tmp_path / "idx")
    loaded = KINDS[kind][1](tmp_path / "idx", mmap=mmap)
    assert (type(loaded), len(loaded), loaded.dim, loaded.metric) == (type(index), N, DIM, metric)
    assert_same_results(index, loaded)
    for query in QUERIES[:3]:
        np.testing.assert_array_equal(index.search(query, 5)[1], loaded.search(query, 5)[1])
    loaded.save(tmp_path / "again")  # nothing is lost, and nothing changes, in any file
    assert contents(tmp_path / "again") == contents(tmp_path / "idx")


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("kind", KINDS)
def test_load_then_add_equals_add_without_saving(tmp_path, kind, metric, mmap):
    """For HNSW this needs the random generator's state: the new levels depend on it."""
    index = built(kind, metric, n=300)
    index.save(tmp_path / "idx")
    loaded = KINDS[kind][1](tmp_path / "idx", mmap=mmap)
    for each in (index, loaded):
        each.add(IDS[300:350], X[300:350])
        each.add(IDS[350:], X[350:])
    assert_same_results(index, loaded)
    index.save(tmp_path / "a")
    loaded.save(tmp_path / "b")
    assert contents(tmp_path / "a") == contents(tmp_path / "b")


@pytest.mark.skipif(len(COMPILED) < 2, reason="needs Numba")
@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("metric", METRICS)
def test_either_hnsw_version_opens_the_others_files(tmp_path, metric, mmap):
    """`compiled` belongs to the machine: it is not in the files, and load can choose it."""
    for saved_by in (False, True):
        index = built(f"hnsw, {'compiled' if saved_by else 'python'}", metric)
        index.save(tmp_path / "idx")
        assert "compiled" not in (tmp_path / "idx" / HEADER).read_text()
        assert HNSWIndex.load(tmp_path / "idx", mmap=mmap).compiled is True  # the default
        python, compiled = (
            HNSWIndex.load(tmp_path / "idx", mmap=mmap, compiled=c) for c in (False, True)
        )
        assert (python.compiled, compiled.compiled) == (False, True)
        ids, dists = index.search_batch(QUERIES, 10)
        for loaded in (python, compiled):
            loaded_ids, loaded_dists = loaded.search_batch(QUERIES, 10)
            np.testing.assert_array_equal(loaded_ids, ids)
            np.testing.assert_allclose(loaded_dists, dists, rtol=1e-5, atol=1e-5)
        assert_same_results(index, compiled if saved_by else python)  # the same version: exact


def test_a_wrong_value_for_compiled_does_not_blame_the_files(tmp_path):
    built("hnsw, python").save(tmp_path / "idx")
    with pytest.raises(ValueError, match="compiled must be") as error:
        HNSWIndex.load(tmp_path / "idx", compiled="yes")
    assert not isinstance(error.value, IndexFileError)


@pytest.mark.parametrize("mmap", [False, True])
def test_cosine_vectors_are_not_normalised_again(tmp_path, mmap):
    index = built("flat", "cosine")
    before = index._store.vectors.copy()
    assert (normalize(before) != before).any()  # so doing it again would show
    for _ in range(3):
        index.save(tmp_path / "idx")
        index = FlatIndex.load(tmp_path / "idx", mmap=mmap)
    np.testing.assert_array_equal(index._store.vectors, before)


def test_settings_changed_after_building_are_saved(tmp_path):
    ivf, hnsw, lsh = built("ivf"), built("hnsw, python"), built("lsh")
    ivf.nprobe, hnsw.ef_search, lsh.n_probes = 7, 33, 5
    ivf.save(tmp_path / "ivf")
    hnsw.save(tmp_path / "hnsw")
    lsh.save(tmp_path / "lsh")
    assert IVFIndex.load(tmp_path / "ivf").nprobe == 7
    assert LSHIndex.load(tmp_path / "lsh").n_probes == 5
    loaded = HNSWIndex.load(tmp_path / "hnsw")
    assert (loaded.ef_search, loaded.m, loaded.ef_construction) == (33, 4, 20)


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_an_empty_index_can_be_saved_and_used_after_loading(tmp_path, kind, mmap):
    KINDS[kind][0]("l2").save(tmp_path / "idx")  # IVF: not trained yet either
    loaded = KINDS[kind][1](tmp_path / "idx", mmap=mmap)
    assert len(loaded) == 0
    assert (loaded.search_batch(QUERIES, 3)[0] == -1).all()
    if kind.startswith("ivf"):
        assert not loaded.is_trained and loaded.nlist == 9
        loaded.build(IDS, X)
    elif kind == "pq" or kind.endswith("int8"):  # it does not know yet what its codes mean
        with pytest.raises(RuntimeError, match="call build"):
            loaded.add(IDS, X)
        loaded.build(IDS, X)
    else:
        for i in range(N):  # one at a time: growing from a capacity of 0
            loaded.add(IDS[i : i + 1], X[i : i + 1])
    want = built(kind)
    if kind == "lsh":  # in l2 a build takes the mean as the origin, an add does not
        want = KINDS[kind][0]("l2")
        want.add(IDS, X)
    assert_same_results(loaded, want)


def test_the_header_is_readable_and_takes_numpy_integers(tmp_path):
    index = IVFIndex(DIM, nlist=np.int64(4), train_size=np.int32(300), seed=np.int64(3))
    index.build(IDS, X)
    index.save(tmp_path / "idx")
    header = json.loads((tmp_path / "idx" / HEADER).read_text())
    assert (header["version"], header["type"], header["dim"]) == (3, "ivf", DIM)
    assert (header["metric"], header["count"], header["rows"]) == ("l2", N, N)
    assert header["params"] == {"nlist": 4, "nprobe": 8, "train_size": 300, "seed": 3}
    assert {f"{name}.npy" for name in header["arrays"]} | {HEADER} == set(contents(tmp_path / "idx"))


def test_the_facade_saves_and_loads_every_index_type(tmp_path):
    for name, cls in INDEXES.items():
        engine = VectorForge(cls(DIM, "cosine", **({"m": 4} if name in ("pq", "ivfpq") else {})))
        engine.index.build(IDS, X)
        engine.save(str(tmp_path / "new" / name))  # makes the parent folder
        for mmap in (False, True):
            loaded = VectorForge.load(str(tmp_path / "new" / name), mmap=mmap)
            assert type(loaded.index) is cls
            assert loaded.search(QUERIES[0], 5) == engine.search(QUERIES[0], 5)


# --- memory-mapping --------------------------------------------------------------------------


def test_mmap_maps_the_files_and_the_first_add_copies_them_into_memory(tmp_path):
    """The cost that Index.load documents: a saved index has no spare room."""
    built("hnsw, python").save(tmp_path / "idx")
    assert not is_mapped(HNSWIndex.load(tmp_path / "idx")._store._data)
    index = HNSWIndex.load(tmp_path / "idx", mmap=True)
    arrays = [index._store._data, index._graph._links0]
    assert all(is_mapped(a) for a in arrays) and index._store.capacity == N
    index.add([10_000], X[:1])
    assert index._store.capacity == index._graph.capacity == 2 * N
    assert not is_mapped(index._store._data) and not is_mapped(index._graph._links0)


def test_writing_to_a_mapped_array_never_reaches_the_file(tmp_path):
    built("hnsw, python").save(tmp_path / "idx")
    before = contents(tmp_path / "idx")
    index = HNSWIndex.load(tmp_path / "idx", mmap=True)
    index._graph._links0[:] = 7
    index._store._data[:] = 7
    assert contents(tmp_path / "idx") == before


@pytest.mark.parametrize("kind", KINDS)
def test_saving_over_the_files_an_index_is_mapping(tmp_path, kind):
    """Writing into those files in place would change, or crash, every index that maps them."""
    index = built(kind, n=300)
    index.save(tmp_path / "idx")
    reader, writer = (KINDS[kind][1](tmp_path / "idx", mmap=True) for _ in range(2))
    writer.save(tmp_path / "idx")  # reads its arrays from the files it replaces
    writer.add(IDS[300:], X[300:])
    writer.save(tmp_path / "idx")
    assert_same_results(reader, index)
    assert_same_results(KINDS[kind][1](tmp_path / "idx"), writer)


# --- folders that are not what they should be --------------------------------------------------


@pytest.fixture(scope="module")
def hnsw():
    """An HNSW index with several layers, built once."""
    return built("hnsw, python")


@pytest.fixture
def saved(tmp_path, hnsw):
    """That index in a folder of its own, for a test to damage."""
    hnsw.save(tmp_path / "idx")
    return tmp_path / "idx"


def assert_refused(folder, match, load=HNSWIndex.load):
    for mmap in (False, True):
        with pytest.raises(IndexFileError, match=match):
            load(folder, mmap=mmap)


def test_other_versions_are_refused(saved):
    for version in (4, 0, "1", None):
        edit_header(saved, version=version)
        assert_refused(saved, re.escape(f"format version {version!r}, but this VectorForge reads"))
        assert_refused(saved, "format version", VectorForge.load)
        before = contents(saved)
        with pytest.raises(IndexFileError, match="format version"):  # nor is it overwritten
            built("flat").save(saved)
        assert contents(saved) == before


def test_missing_folders_and_other_folders_are_refused(tmp_path, saved):
    assert_refused(tmp_path / "nothing", "there is no saved index at")
    (tmp_path / "empty").mkdir()
    assert_refused(tmp_path / "empty", "is not a saved index: it has no header.json")
    assert_refused(saved, "holds a 'hnsw' index, not 'flat'", FlatIndex.load)
    edit_header(saved, type=["hnsw"])
    assert_refused(saved, "unknown type", VectorForge.load)
    edit_header(saved, format="something else")
    assert_refused(saved, "does not describe a VectorForge index")
    for text in ("[]", "{", "\x00"):
        (saved / HEADER).write_text(text)
        assert_refused(saved, "header.json")


def test_array_names_cannot_lead_out_of_the_folder(tmp_path, saved):
    np.save(tmp_path / "outside.npy", X)
    for names in (["../outside"], [str(tmp_path / "outside")], "vectors", None, [1]):
        edit_header(saved, arrays=names)
        assert_refused(saved, "'arrays' must be a list of array names")


@pytest.mark.parametrize("kind", KINDS)
def test_every_missing_or_cut_off_file_is_reported(tmp_path, kind):
    built(kind).save(tmp_path / "idx")
    for file in (tmp_path / "idx").glob("*.npy"):
        whole = file.read_bytes()
        file.unlink()
        assert_refused(tmp_path / "idx", f"{file.name} is missing", KINDS[kind][1])
        for size in (0, 50, 128, len(whole) - 1):  # nothing, half a header, no data, a byte short
            file.write_bytes(whole[:size])
            assert_refused(tmp_path / "idx", f"cannot read .*{file.name}", KINDS[kind][1])
        # Damage in the header's text. NumPy raises a TokenError for the first, a TypeError for the second.
        for good, damaged in ((b"'shape'", b"'shape "), (b" 'shape'", b"b'shape'")):
            assert good in whole
            file.write_bytes(whole.replace(good, damaged))
            assert_refused(tmp_path / "idx", f"cannot read .*{file.name}", KINDS[kind][1])
        file.write_bytes(whole)
    KINDS[kind][1](tmp_path / "idx")  # whole again


def test_a_file_from_another_index_is_reported(tmp_path, saved):
    built("flat", n=300).save(tmp_path / "other")
    for name in ("vectors", "sq_norms", "ids"):
        whole = (saved / f"{name}.npy").read_bytes()
        (saved / f"{name}.npy").write_bytes((tmp_path / "other" / f"{name}.npy").read_bytes())
        assert_refused(saved, rf"{name}.npy holds .*300.*, expected .*{N}")
        (saved / f"{name}.npy").write_bytes(whole)
    np.save(saved / "vectors.npy", X.astype(np.float64))
    assert_refused(saved, "vectors.npy holds float64")


class Bomb:
    """Unpickling this creates a file: what a harmful file could do with any code."""

    def __init__(self, target):
        self.target = str(target)

    def __reduce__(self):
        return open, (self.target, "w")


def test_pickled_files_are_refused_and_never_run(tmp_path, saved):
    bomb = Bomb(tmp_path / "it ran")
    np.save(saved / "vectors.npy", np.array([bomb], dtype=object), allow_pickle=True)
    assert_refused(saved, "cannot read .*vectors.npy")
    (saved / "vectors.npy").write_bytes(pickle.dumps(bomb))
    assert_refused(saved, "cannot read .*vectors.npy")
    assert not (tmp_path / "it ran").exists()


def _set(where, value):
    def change(array):
        array[where] = value

    return change


# What compiled code would follow without looking: each must be refused before it can.
DAMAGE = {
    "a link past the last node": ("links0", _set((5, 0), N), "node that does not exist"),
    "a link below -1": ("links0", _set((5, 0), -2), "node that does not exist"),
    "an upper link past the last node": ("upper", _set((0, 0), N), "node that does not exist"),
    "a hole in a list": ("links0", _set((5, 0), -1), "does not match its links"),
    "a count that is too low": ("count0", _set(5, 0), "does not match its links"),
    "a count above 2M": ("count0", _set(5, 9), "length is not in 0..8"),
    "a negative count": ("count0", _set(5, -1), "length is not in 0..8"),
    "an upper count above M": ("upper_count", _set(0, 5), "length is not in 0..4"),
    "a level below -1": ("levels", _set(5, -2), "level below -1"),
    "a deleted node with links": ("levels", _set(5, -1), "from or to a deleted node"),
    "a level that is too high": ("levels", _set(5, 9), "upper.npy holds"),
    "the same id twice": ("ids", _set(5, int(IDS[6])), "same id more than once"),
    "a negative id": ("ids", _set(5, -2), "negative id"),
    "a tombstone too many": ("ids", _set(5, -1), f"{N - 1} live ids, expected {N}"),
}


@pytest.mark.parametrize("what", DAMAGE)
def test_damaged_numbers_are_found_before_a_search_can_use_them(saved, what):
    name, change, message = DAMAGE[what]
    array = np.load(saved / f"{name}.npy")
    change(array)
    np.save(saved / f"{name}.npy", array)
    assert_refused(saved, f"is damaged: .*{message}")


def test_an_upper_link_to_a_node_below_that_layer_is_found(saved):
    """The link is a real node, but the place compiled code would compute for its list is not."""
    levels, upper = np.load(saved / "levels.npy"), np.load(saved / "upper.npy")
    upper[0, 0] = np.flatnonzero(levels == 0)[0]
    np.save(saved / "upper.npy", upper)
    assert_refused(saved, "does not live on that layer")


def test_a_wrong_entry_point_is_found(saved):
    state = json.loads((saved / HEADER).read_text())["state"]
    below_the_top = int(np.flatnonzero(np.load(saved / "levels.npy") == 0)[0])
    for entry in (N, -1, -2, below_the_top, 1.5, None, "0"):
        edit_header(saved, state=state | {"entry_point": entry})
        assert_refused(saved, "entry point")


def test_other_damage_in_the_header_is_one_clear_error(saved):
    header = json.loads((saved / HEADER).read_text())
    params, state = header["params"], header["state"]
    for changes in (
        {"count": N - 1}, {"rows": N - 1}, {"count": None}, {"dim": 0}, {"dim": "12"}, {"metric": "l1"},
        {"params": params | {"m": 1}}, {"params": params | {"m": 5}}, {"params": []},
        {"params": params | {"unknown": 1}}, {"params": params | {"ef_search": 0}},
        {"state": None}, {"state": {}}, {"state": state | {"rng": {}}},
        {"state": state | {"rng": state["rng"] | {"bit_generator": "MT19937"}}},
        {"arrays": header["arrays"][1:]},
    ):  # fmt: skip
        edit_header(saved, **(header | changes))
        assert_refused(saved, "is damaged")
    edit_header(saved, **header)
    HNSWIndex.load(saved)


def test_damaged_ivf_cells_are_found(tmp_path):
    index = built("ivf")
    for name, where, value in (("labels", 5, 9), ("labels", 5, -2)):
        index.save(tmp_path / "idx")
        array = np.load(tmp_path / "idx" / f"{name}.npy")
        array[where] = value
        np.save(tmp_path / "idx" / f"{name}.npy", array)
        assert_refused(tmp_path / "idx", "cell that does not exist", IVFIndex.load)
    index.save(tmp_path / "idx")
    np.save(tmp_path / "idx" / "centroids.npy", index.centroids[:-1])
    assert_refused(tmp_path / "idx", "centroid_sq_norms.npy holds", IVFIndex.load)
    # Vectors but no cells: without a check, every search would silently find nothing.
    edit_header(tmp_path / "idx", arrays=["vectors", "sq_norms", "ids"])
    assert_refused(tmp_path / "idx", "no 'centroids'", IVFIndex.load)


# --- what a save may replace -------------------------------------------------------------------


def test_a_save_only_replaces_an_index(tmp_path):
    index = built("flat")
    (tmp_path / "file").write_text("mine")
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "cat.npy").write_text("mine")
    index.save(tmp_path / "idx")
    np.save(tmp_path / "idx" / "my_vectors.npy", X)  # somebody's own file inside our folder
    for name, message in (
        ("file", "is a file"),
        ("photos", "is no saved index"),
        ("idx", "my_vectors.npy"),
    ):
        with pytest.raises(IndexFileError, match=message):
            index.save(tmp_path / name)
    assert (tmp_path / "file").read_text() == "mine"
    assert contents(tmp_path / "photos") == {"cat.npy": b"mine"}
    assert (tmp_path / "idx" / "my_vectors.npy").exists()
    assert {p.name for p in tmp_path.iterdir()} == {"file", "photos", "idx"}  # no leftovers
    (tmp_path / "empty").mkdir()
    index.save(tmp_path / "empty")
    assert_same_results(FlatIndex.load(tmp_path / "empty"), index)
    with pytest.raises(IndexFileError, match="cannot be an index folder"):
        index.save("/")


def test_a_link_to_an_index_folder_stays_a_link(tmp_path):
    (tmp_path / "disk").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "disk" / "idx")
    for n in (200, 300):
        built("flat", n=n).save(tmp_path / "link")
        assert (tmp_path / "link").is_symlink()
        assert len(FlatIndex.load(tmp_path / "disk" / "idx")) == n


# --- a save that fails ---------------------------------------------------------------------------


def _fail_on_call(monkeypatch, owner, name, number):
    """Make the number-th call of owner.name raise what a full or broken disk raises."""
    real, calls = getattr(owner, name), []

    def failing(*args, **kwargs):
        calls.append(args)
        if len(calls) == number:
            raise OSError(28, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, failing)


@pytest.mark.parametrize("there_before", [True, False])
@pytest.mark.parametrize(
    ("owner", "name", "number"),
    [
        (np, "save", 1),  # the first array
        (np, "save", 3),  # the last array
        (persistence, "_sync", 4),  # the header
        (persistence, "_sync_folder", 1),  # everything written, nothing renamed
        (Path, "rename", 1),  # the first rename: the old index out of the way
        (Path, "rename", 2),  # the second: the new one into its place
    ],
)
def test_a_failed_save_leaves_things_as_they_were(
    tmp_path, monkeypatch, owner, name, number, there_before
):
    if there_before:
        built("flat", n=200).save(tmp_path / "idx")
    elif (name, number) == ("rename", 2):
        pytest.skip("with nothing to replace there is only one rename")
    before = contents(tmp_path / "idx") if there_before else None
    with monkeypatch.context() as patch:
        _fail_on_call(patch, owner, name, number)
        with pytest.raises(OSError, match="No space left"):
            built("flat", n=300).save(tmp_path / "idx")
    assert [p.name for p in tmp_path.iterdir()] == (["idx"] if there_before else [])
    if there_before:
        assert contents(tmp_path / "idx") == before
    built("flat", n=300).save(tmp_path / "idx")  # and the next save works
    assert len(FlatIndex.load(tmp_path / "idx")) == 300


def test_failing_to_delete_the_old_copy_is_only_a_warning(tmp_path, monkeypatch):
    built("flat", n=200).save(tmp_path / "idx")
    with monkeypatch.context() as patch:
        _fail_on_call(patch, Path, "unlink", 1)
        with pytest.warns(UserWarning, match="saved, but could not delete the old copy"):
            built("flat", n=300).save(tmp_path / "idx")
    assert len(FlatIndex.load(tmp_path / "idx")) == 300
    built("flat", n=350).save(tmp_path / "idx")  # the next save clears it away
    assert [p.name for p in tmp_path.iterdir()] == ["idx"]


# --- a program that dies while saving ------------------------------------------------------------

# Saves over the index in root/1/idx, root/2/idx, ... In folder number i, a copy of the program
# dies just before the i-th time that it creates, opens, renames or deletes something there;
# os._exit ends it like a kill, without running any `except` or `finally`. Prints each such
# moment, until a save gets to its end.
CRASHER = """
import itertools, os, sys
from pathlib import Path
import numpy as np
from vectorforge.engine import VectorForge

root, before = Path(sys.argv[1]), sys.argv[2]
EVENTS = {"open", "os.mkdir", "os.rename", "os.remove", "os.rmdir"}
old, new = VectorForge.create(2), VectorForge.create(2)
old.insert([1, 2], np.eye(2), [{"save": "old"}] * 2)
new.insert([3, 4, 5], np.ones((3, 2)), [{"save": "new"}] * 3)
for stop_at in itertools.count(1):
    folder = root / str(stop_at)
    old.save(folder / "idx")
    if before != "saved":  # an earlier save died between its two renames
        (folder / "idx").rename(folder / ".idx.vectorforge-old")
        (folder / ".idx.vectorforge-new").mkdir()
        (folder / ".idx.vectorforge-new" / "vectors.npy").write_text("unfinished")
    if before == "interrupted, then an empty folder":
        (folder / "idx").mkdir()
    pid = os.fork()
    if pid == 0:
        seen = 0
        def die(event, args):
            global seen
            if event in EVENTS and str(folder) in str(args[0]):
                seen += 1
                if seen == stop_at:
                    os.write(1, f"{event} {Path(args[0]).name}\\n".encode())
                    os._exit(1)
        sys.addaudithook(die)
        new.save(folder / "idx")
        os._exit(0)
    if os.waitpid(pid, 0)[1] == 0:
        break
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("before", ["saved", "interrupted", "interrupted, then an empty folder"])
def test_a_program_that_dies_at_any_moment_loses_no_index(tmp_path, before):
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1"}  # one thread, so that forking is safe
    run = subprocess.run(
        [sys.executable, "-c", CRASHER, str(tmp_path), before],
        env=env, capture_output=True, text=True, check=True,
    )  # fmt: skip
    moments = run.stdout.splitlines()
    assert len(moments) >= 15 and moments.count("os.rename idx") == 1
    assert moments.count("os.rename .idx.vectorforge-new") == 1

    found = []
    for i, moment in enumerate(moments, start=1):
        path = tmp_path / str(i) / "idx"
        for folder in path.parent.iterdir():  # wherever there is a header, everything is there
            files = contents(folder)
            if HEADER in files:
                names = json.loads(files[HEADER])["arrays"]
                assert {f"{name}.npy" for name in names} <= set(files), (moment, folder.name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = [VectorForge.load(path, mmap=mmap) for mmap in (False, True)]
        ids = {tuple(engine.index._store.row_to_id.tolist()) for engine in loaded}
        assert ids in ({(1, 2)}, {(3, 4, 5)}), moment  # one whole index, never a mixture
        save = "old" if ids == {(1, 2)} else "new"  # and the metadata from the same save
        assert all(engine.metadata(i) == {"save": save} for engine in loaded for i in min(ids))
        assert all(len(engine.search([0, 0], 9, where={"save": save})) == len(engine) for engine in loaded)
        # Not ResourceWarning: Python may free the SQLite connections of earlier tests just now.
        ours = [w for w in caught if not issubclass(w.category, ResourceWarning)]
        recovered = [str(w.message) for w in ours]
        assert all(".idx.vectorforge-old" in message for message in recovered)  # says where
        found.append((save, bool(recovered)))

        FlatIndex(2).save(path)  # the next save works and leaves nothing behind
        assert [p.name for p in path.parent.iterdir()] == ["idx"]
        assert len(FlatIndex.load(path)) == 0

    # First always the old index, then always the new one. Between the two renames `idx` is
    # missing, and only then does loading fall back to the old copy with a warning.
    versions = [version for version, _ in found]
    assert versions == sorted(versions, reverse=True) and set(versions) == {"old", "new"}
    between = moments.index("os.rename .idx.vectorforge-new")
    assert found[between] == ("old", True) and found[between + 1] == ("new", False)
    if before == "saved":
        assert [warned for _, warned in found].count(True) == 1
