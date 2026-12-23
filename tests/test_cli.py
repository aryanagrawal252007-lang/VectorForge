"""Tests for the command line, run in-process with Typer's CliRunner (no subprocess)."""

import numpy as np
import pytest
from typer.testing import CliRunner

from vectorforge.cli import app

runner = CliRunner()
POINTS = np.array([[0, 0], [1, 0], [0, 2], [3, 3], [-1, -1]], dtype=np.float32)


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "paper.npy"
    np.save(path, POINTS)
    return path


def search(*args):
    return runner.invoke(app, ["search", *map(str, args)])


def table(output: str) -> list[tuple[int, float]]:
    """The (id, distance) pairs in the printed result table (after the summary + header)."""
    lines = output.strip().splitlines()[2:]
    return [(int(i), float(d)) for _, i, d in (line.split() for line in lines)]


def test_prints_the_hand_computed_answer(data):
    result = search(data, "--query", "1,1", "-k", 5)
    assert result.exit_code == 0, result.output
    assert table(result.stdout) == [(1, 1.0), (0, 2.0), (2, 2.0), (3, 8.0), (4, 8.0)]
    assert "squared Euclidean" in result.stdout


def test_ids_file_and_metric(data, tmp_path):
    ids = tmp_path / "ids.npy"
    np.save(ids, np.array([10, 11, 12, 13, 14]))
    result = search(data, "-q", "1,1", "-k", 3, "--metric", "cosine", "--ids", ids)
    assert result.exit_code == 0, result.output
    assert [i for i, _ in table(result.stdout)] == [13, 11, 12]


def test_k_larger_than_n_prints_each_vector_once(data):
    result = search(data, "-q", "1,1", "-k", 50)
    assert result.exit_code == 0, result.output
    assert len(table(result.stdout)) == 5


def test_query_accepts_spaces_and_decimals(data):
    result = search(data, "-q", " 0.5, -1e0 ", "-k", 1)
    assert result.exit_code == 0, result.output
    # (0.5, -1) is 1.25 from both (0, 0) and (1, 0): a tie, so the lower id 0 wins
    assert table(result.stdout) == [(0, 1.25)]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["-q", "1,1,1"], "has 3 numbers"),
        (["-q", "1,abc"], "numbers separated by commas"),
        (["-q", "1,1", "--metric", "manhattan"], "unknown metric"),
    ],
    ids=["wrong-dim", "not-a-number", "bad-metric"],
)
def test_bad_query_or_metric(data, args, message):
    result = search(data, *args)
    assert result.exit_code == 1
    assert message in result.stderr
    assert "Traceback" not in result.output


def test_wrong_number_of_ids(data, tmp_path):
    ids = tmp_path / "ids.npy"
    np.save(ids, np.array([1, 2, 3]))
    result = search(data, "-q", "1,1", "--ids", ids)
    assert result.exit_code == 1
    assert "one id per vector" in result.stderr


def test_data_must_be_2d(tmp_path):
    path = tmp_path / "flat.npy"
    np.save(path, np.arange(5.0))
    result = search(path, "-q", "1")
    assert result.exit_code == 1
    assert "2-D array" in result.stderr


def test_pickled_file_is_refused(tmp_path):
    """np.save writes object arrays with pickle; loading one could run arbitrary code."""
    path = tmp_path / "evil.npy"
    np.save(path, np.array([{"a": 1}, {"b": 2}], dtype=object))
    result = search(path, "-q", "1")
    assert result.exit_code == 1
    assert "cannot read" in result.stderr


def test_missing_file_and_k_below_one(data):
    assert search("nope.npy", "-q", "1").exit_code == 2  # 2 = usage error (Click)
    assert search(data, "-q", "1,1", "-k", 0).exit_code == 2


def test_help_lists_the_search_command():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "search" in result.stdout
