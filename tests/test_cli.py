"""Tests for the command line, run in-process with Typer's CliRunner (no subprocess)."""

import json
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

from vectorforge.cli import app
from vectorforge.datasets import make_clustered
from vectorforge.engine import INDEXES, VectorForge

runner = CliRunner()
POINTS = np.array([[0, 0], [1, 0], [0, 2], [3, 3], [-1, -1]], dtype=np.float32)
RECORDS = [{"year": 2020 + i, "topic": "even" if i % 2 == 0 else "odd"} for i in range(5)]
# A setting for every index type, so that --set is tested with all of them.
BUILDS = {"flat": [], "ivf": ["nlist=10"], "hnsw": ["m=8"], "lsh": ["n_bits=6"],
          "pq": ["m=8"], "ivfpq": ["m=8", "nlist=10"]}  # fmt: skip


def run(*args, code=0):
    """Run one command and check its exit code. A bug (any other exception) fails the test."""
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == code, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    return result


def error(*args):
    """The message of a command that must be refused: exactly one line, and nothing on stdout."""
    result = run(*args, code=1)
    lines = result.stderr.splitlines()
    assert len(lines) == 1 and lines[0].startswith("Error: "), result.stderr
    assert result.stdout == ""
    return lines[0]


def table(output: str) -> list[tuple[int, float]]:
    """The (id, distance) pairs of one query's table (after the summary and the column names)."""
    rows = [line.split(maxsplit=3) for line in output.strip().splitlines()[2:]]
    return [(int(row[1]), float(row[2])) for row in rows]


def files(folder) -> dict[str, bytes]:
    return {file.name: file.read_bytes() for file in folder.iterdir()}


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "paper.npy"
    np.save(path, POINTS)
    return path


@pytest.fixture
def paper(tmp_path, data):
    """The paper example as a collection, with metadata."""
    folder = tmp_path / "paper"
    run("create", folder, "--dim", 2)
    run("insert", folder, data, "--metadata", write_jsonl(tmp_path / "m.jsonl", RECORDS))
    return folder


# --- searching ---------------------------------------------------------------------------


def test_prints_the_hand_computed_answer(paper):
    result = run("search", paper, "--query", "1,1", "-k", 5)
    assert table(result.stdout) == [(1, 1.0), (0, 2.0), (2, 2.0), (3, 8.0), (4, 8.0)]
    assert "squared Euclidean" in result.stdout


def test_ids_file_and_metric(tmp_path, data):
    ids = tmp_path / "ids.npy"
    np.save(ids, np.array([10, 11, 12, 13, 14]))
    run("create", tmp_path / "c", "--dim", 2, "--metric", "cosine")
    run("insert", tmp_path / "c", data, "--ids", ids)
    result = run("search", tmp_path / "c", "-q", "1,1", "-k", 3)
    assert [i for i, _ in table(result.stdout)] == [13, 11, 12]
    assert "1 - cosine" in result.stdout


@pytest.mark.parametrize("k", [50, 10**18])
def test_k_larger_than_n_prints_each_vector_once(paper, k):
    assert len(table(run("search", paper, "-q", "1,1", "-k", k).stdout)) == 5


def test_query_accepts_spaces_and_decimals(paper):
    # (0.5, -1) is 1.25 from both (0, 0) and (1, 0): a tie, so the lower id 0 wins
    assert table(run("search", paper, "-q", " 0.5, -1e0 ", "-k", 1).stdout) == [(0, 1.25)]


def test_where_limits_the_search_and_metadata_is_shown(paper):
    result = run("search", paper, "-q", "1,1", "--where", '{"year": {"gte": 2021}, "topic": "even"}')
    assert table(result.stdout) == [(2, 2.0), (4, 8.0)]
    assert '{"topic": "even", "year": 2022}' in result.stdout


def test_query_file_with_one_or_several_queries(paper, tmp_path):
    np.save(tmp_path / "one.npy", np.array([1.0, 1.0]))
    np.save(tmp_path / "two.npy", np.array([[1.0, 1.0], [3.0, 3.0]]))
    one = run("search", paper, "--query-file", tmp_path / "one.npy", "-k", 1)
    assert table(one.stdout) == [(1, 1.0)]
    lines = run("search", paper, "--query-file", tmp_path / "two.npy", "-k", 1).stdout.splitlines()
    assert lines[1] == "query 0" and lines[3].split()[1] == "1"
    assert lines[4] == "query 1" and lines[6].split()[1] == "3"


def test_search_settings_count_for_one_search_only(tmp_path):
    ds = make_clustered(400, 16, 10, n_queries=1, seed=0)
    np.save(tmp_path / "x.npy", ds.vectors)
    np.save(tmp_path / "q.npy", ds.queries[0])
    folder = tmp_path / "c"
    run("create", folder, "--dim", 16)
    run("insert", folder, tmp_path / "x.npy")
    query = ("search", folder, "--query-file", tmp_path / "q.npy", "-k", 100)
    exact = table(run(*query).stdout)
    run("build", folder, "--index", "ivf", "--set", "nlist=20", "--set", "nprobe=2")
    before = files(folder)
    assert table(run(*query).stdout) != exact
    assert table(run(*query, "--set", "nprobe=20").stdout) == exact
    assert files(folder) == before


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-q", "1,1,1"], "has 3 numbers"),
        (["-q", "1,abc"], "numbers separated by commas"),
        (["-q", "1,nan"], "NaN"),
        ([], "either --query or --query-file"),
        (["-q", "1,1", "--where", '{"year":'], "must be JSON"),
        (["-q", "1,1", "--where", "[2020]"], "must be a JSON object"),
        (["-q", "1,1", "--where", '{"year": {"above": 3}}'], "above"),
        (["-q", "1,1", "--set", "nprobe=3"], "no search setting of this flat index"),
    ],
)  # fmt: skip
def test_bad_searches(paper, args, message):
    assert message in error("search", paper, *args)


# --- the whole path ----------------------------------------------------------------------


@pytest.mark.parametrize("index", INDEXES)
def test_all_commands_do_what_the_engine_does(tmp_path, index):
    """create, insert, build, insert more, delete, search: every command loads and saves the
    folder, and the end is the same as in one Python program that never did."""
    ds = make_clustered(500, 16, 10, n_queries=1, seed=1)
    first, more = tmp_path / "first.npy", tmp_path / "more.npy"
    np.save(first, ds.vectors[:400])
    np.save(more, ds.vectors[400:])
    np.save(tmp_path / "q.npy", ds.queries[0])
    records = [{"part": i % 3} for i in range(400)]
    folder = tmp_path / "c"
    run("create", folder, "--dim", 16)
    run("insert", folder, first, "--metadata", write_jsonl(tmp_path / "m.jsonl", records))
    run("build", folder, "--index", index, *(a for s in BUILDS[index] for a in ("--set", s)))
    assert "ids 400 to 499" in run("insert", folder, more).stdout

    engine = VectorForge.create(16)
    engine.insert(np.arange(400), ds.vectors[:400], records)
    engine.build(index, **{k: int(v) for k, v in (s.split("=") for s in BUILDS[index])})
    engine.insert(np.arange(400, 500), ds.vectors[400:])
    gone = [hit.id for hit in engine.search(ds.queries[0], 3)]
    engine.delete(gone)
    run("delete", folder, *gone)

    for where in (None, {"part": 1}):
        want = [(i, float(f"{d:.4f}")) for i, d in engine.search(ds.queries[0], 10, where=where)]
        args = [] if where is None else ["--where", json.dumps(where)]
        result = run("search", folder, "--query-file", tmp_path / "q.npy", "-k", 10, *args)
        assert table(result.stdout) == want
        assert len(want) == 10

    shown = dict(line.split(maxsplit=1) for line in run("info", folder).stdout.splitlines()[:6])
    assert shown["index"].split()[0] == index
    assert (shown["vectors"], shown["deleted"].split()[0]) == ("497", "3")


# --- a command that fails changes nothing -------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["insert", "DATA", "--ids", "IDS"], "already in the store"),
        (["insert", "WIDE"], "shape (B, 2)"),
        (["insert", "DATA", "--metadata", "SHORT"], "one dict for each of 5"),
        (["insert", "DATA", "--metadata", "BROKEN"], "line 2"),
        (["insert", "DATA", "--metadata", "NO_DICT"], "line 1: must be an object"),
        (["delete", 1, 77], "[77]"),
        (["build", "--index", "tree"], "unknown index 'tree'"),
        (["build", "--index", "hnsw", "--set", "nlist=3"], "no setting 'nlist'; it has: m,"),
        (["build", "--index", "hnsw", "--set", "m"], "NAME=VALUE"),
        (["build", "--index", "hnsw", "--set", "m=4", "--set", "m=8"], "twice"),
        (["build", "--index", "hnsw", "--set", "m=four"], "'four'"),
        (["build", "--index", "hnsw", "--threads", 2], "one thread"),
        (["build", "--index", "ivf", "--set", "nlist=6"], "at least 6 vectors"),
        (["build", "--index", "pq", "--set", "m=3"], "m must divide dim"),
    ],
)  # fmt: skip
def test_a_refused_change_leaves_the_folder_as_it_was(paper, data, tmp_path, args, message):
    np.save(tmp_path / "ids.npy", np.arange(4, 9))  # 4 is taken
    np.save(tmp_path / "wide.npy", np.zeros((2, 3)))
    write_jsonl(tmp_path / "short.jsonl", RECORDS[:3])
    (tmp_path / "broken.jsonl").write_text('{"a": 1}\n{"a": \n')
    (tmp_path / "no_dict.jsonl").write_text("[1]\n")
    names = {"DATA": data, "IDS": tmp_path / "ids.npy", "WIDE": tmp_path / "wide.npy",
             "SHORT": tmp_path / "short.jsonl", "BROKEN": tmp_path / "broken.jsonl",
             "NO_DICT": tmp_path / "no_dict.jsonl"}  # fmt: skip
    before = files(paper)
    command, *rest = args
    assert message in error(command, paper, *(names.get(a, a) for a in rest))
    assert files(paper) == before


def test_wrong_files(tmp_path, paper, data):
    np.save(tmp_path / "flat.npy", np.arange(5.0))
    assert "2-D array" in error("insert", paper, tmp_path / "flat.npy")
    np.save(tmp_path / "three.npy", np.array([7, 8, 9]))
    assert "one id per vector" in error("insert", paper, data, "--ids", tmp_path / "three.npy")
    # np.save writes object arrays with pickle; loading one could run any code
    np.save(tmp_path / "evil.npy", np.array([{"a": 1}, {"b": 2}], dtype=object))
    assert "cannot read" in error("insert", paper, tmp_path / "evil.npy")
    (tmp_path / "empty.npy").touch()
    assert "cannot read" in error("insert", paper, tmp_path / "empty.npy")
    for command in (["search", "-q", "1,1"], ["info"], ["delete", 1], ["build", "--index", "hnsw"]):
        assert "no saved index" in error(command[0], tmp_path / "nothing", *command[1:])


# --- create and build --------------------------------------------------------------------


def test_create_never_replaces_anything(paper, data, tmp_path):
    before = files(paper)
    assert "exists already" in error("create", paper, "--dim", 3)
    assert files(paper) == before
    assert "exists already" in error("create", data, "--dim", 3)


def test_create_keeps_a_collection_whose_save_was_interrupted(paper):
    """Between the two renames of a save the folder is missing, and the only good copy is .old."""
    paper.rename(paper.with_name(".paper.vectorforge-old"))
    with pytest.warns(UserWarning, match="interrupted"):
        assert "exists already" in error("create", paper, "--dim", 3)
    with pytest.warns(UserWarning, match="interrupted"):
        found = run("search", paper, "-q", "1,1")
    assert len(table(found.stdout)) == 5
    with pytest.warns(UserWarning, match="interrupted"):
        about = run("info", paper)
    assert "interrupted" in about.stdout


def test_create_refuses_a_wrong_metric_or_dimension(tmp_path):
    assert "unknown metric" in error("create", tmp_path / "c", "--dim", 2, "--metric", "manhattan")
    assert not (tmp_path / "c").exists()
    run("create", tmp_path / "c", "--dim", 0, code=2)


def test_an_empty_collection(tmp_path):
    folder = tmp_path / "c"
    run("create", folder, "--dim", 2)
    assert table(run("search", folder, "-q", "1,1").stdout) == []
    assert "empty" in error("build", folder, "--index", "ivf")


def test_build_to_another_folder_keeps_the_exact_vectors(paper, tmp_path):
    before, other = files(paper), tmp_path / "small"
    result = run("build", paper, "--index", "flat", "--set", "storage=int8", "--to", other)
    assert "note" not in result.stdout
    assert files(paper) == before
    assert "int8" in run("info", other).stdout
    # From rounded vectors nothing else is built, but the exact ones are still there.
    assert "exact vectors are gone" in error("build", other, "--index", "hnsw")
    assert "exists already" in error("build", paper, "--index", "hnsw", "--to", other)
    assert "note" in run("build", paper, "--index", "flat", "--set", "storage=int8").stdout


@pytest.mark.parametrize("setting", ["index=5", "n_threads=2", "self=1"])
def test_a_setting_named_like_an_argument_is_an_error_and_no_traceback(paper, setting):
    before = files(paper)
    assert "no setting" in error("build", paper, "--index", "ivf", "--set", setting)
    assert files(paper) == before


# --- serve (test_api.py tests the server itself) -------------------------------------------


def test_serve_listens_on_this_computer_only(paper, monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda api, **options: started.update(options, api=api))
    run("serve", "--data", paper.parent, "--port", 8123)
    assert (started["host"], started["port"]) == ("127.0.0.1", 8123)
    assert started["api"].title == "VectorForge"


def test_serve_says_what_is_wrong(paper, monkeypatch):
    pytest.importorskip("uvicorn")
    (paper / "header.json").write_text("{")
    assert "header.json" in run("serve", "--data", paper.parent, code=1).stderr
    monkeypatch.setitem(sys.modules, "uvicorn", None)  # as if it were not installed
    assert "pip install 'vectorforge[api]'" in error("serve", "--data", paper.parent)


# --- bench, and Typer's own checks --------------------------------------------------------


def test_bench_compares_all_indexes():
    lines = run("bench", "--n", 300, "--dim", 16, "--queries", 5).stdout.splitlines()
    rows = {line.split()[0]: line.split()[1:] for line in lines[3:]}
    assert list(rows) == list(INDEXES)
    assert rows["flat"][0] == "1.000" and rows["flat"][2] == "1.0x"


def test_bench_always_has_brute_force_to_compare_with():
    result = run("bench", "--n", 200, "--dim", 8, "--queries", 3, "--index", "lsh", "--data", "random")
    assert [line.split()[0] for line in result.stdout.splitlines()[3:]] == ["flat", "lsh"]
    assert "unknown index" in error("bench", "--n", 200, "--index", "tree")


def test_usage_errors_exit_with_2(paper, tmp_path):
    run("search", paper, "-q", "1,1", "-k", 0, code=2)
    run("insert", paper, tmp_path / "nope.npy", code=2)
    run("delete", paper, "one", code=2)
    run("bench", "--data", "real", code=2)


def test_help_lists_the_commands():
    text = run("--help").stdout
    assert all(f" {name} " in text for name in
               ("create", "insert", "build", "search", "delete", "info", "bench"))  # fmt: skip
