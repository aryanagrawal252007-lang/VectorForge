"""The REST API: every address, every error, and what happens when many requests come at once.

Simple questions use FastAPI's TestClient, which calls the app without a network. Questions about
threads use a real server, because there all requests share one event loop and its 40 threads.
"""

import http.client
import json
import logging
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import anyio.to_thread
import uvicorn

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # it would rather have httpx2, but works with httpx
    from fastapi.testclient import TestClient

from vectorforge import api
from vectorforge.api import MAX_BATCH, MAX_CHANGES, MAX_DIM, create_app
from vectorforge.engine import INDEXES, VectorForge
from vectorforge.persistence import HEADER, IndexFileError

LONG = 20  # seconds: far more than any step needs, so reaching it means "stuck"
JSON = {"Content-Type": "application/json"}
# The paper example from step 9, with metadata.
IDS = [10, 11, 12, 13, 14]
POINTS = [[0, 0], [1, 0], [0, 2], [3, 3], [-1, -1]]
METADATA = [{"year": year} for year in (2019, 2020, 2021, 2022, 2023)]


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


@pytest.fixture
def papers(client):
    """A client whose server has the collection `papers`: five points in two dimensions."""
    assert client.post("/collections", json={"name": "papers", "dim": 2}).status_code == 201
    body = {"ids": IDS, "vectors": POINTS, "metadata": METADATA}
    assert client.post("/collections/papers/vectors", json=body).status_code == 201
    return client


def hits(response):
    assert response.status_code == 200, response.text
    return [(hit["id"], hit["distance"]) for hit in response.json()["hits"]]


# --- every address -------------------------------------------------------------------------


def test_paper_example_by_hand(papers):
    """q = (1, 1): squared distances 2, 1, 2, 8, 8 (ids 10..14); ties go to the lower id."""
    answer = papers.post("/collections/papers/search", json={"vector": [1, 1], "k": 3})
    assert answer.json() == {
        "hits": [
            {"id": 11, "distance": 1.0, "metadata": {"year": 2020}},
            {"id": 10, "distance": 2.0, "metadata": {"year": 2019}},
            {"id": 12, "distance": 2.0, "metadata": {"year": 2021}},
        ]
    }


def test_search_with_a_filter(papers):
    body = {"vector": [1, 1], "where": {"year": {"gte": 2021}}}
    assert hits(papers.post("/collections/papers/search", json=body)) == [(12, 2), (13, 8), (14, 8)]


def test_create_list_and_info(client):
    assert client.get("/collections").json() == {"collections": []}
    body = {"name": "b", "dim": 8, "metric": "cosine", "index": "hnsw", "settings": {"m": 4}}
    made = client.post("/collections", json=body)
    assert made.status_code == 201
    info = made.json()
    assert (info["name"], info["index"], info["settings"]["m"]) == ("b", "hnsw", 4)
    assert (info["dim"], info["metric"], info["vectors"]) == (8, "cosine", 0)
    client.post("/collections", json={"name": "a", "dim": 2})
    assert client.get("/collections").json() == {"collections": ["a", "b"]}
    assert client.get("/collections/b").json() == info


def test_ids_can_be_left_out(papers):
    body = {"vectors": [[5, 5], [6, 6]]}
    answer = papers.post("/collections/papers/vectors", json=body)
    assert answer.json() == {"ids": [15, 16]}  # the largest one was 14


def test_delete_forgets_the_vector_and_its_metadata(papers):
    answer = papers.post("/collections/papers/delete", json={"ids": [11]})
    assert (answer.status_code, answer.json()) == (200, {"ids": [11]})
    body = {"vector": [1, 1], "k": 2}
    assert hits(papers.post("/collections/papers/search", json=body)) == [(10, 2), (12, 2)]
    assert papers.get("/collections/papers").json()["with_metadata"] == 4


@pytest.mark.parametrize("name", INDEXES)
def test_every_index_answers_as_a_direct_call_does(client, name):
    """Built through the API or by the engine: the same hits, bit for bit."""
    rng = np.random.default_rng(3)
    vectors, queries = rng.standard_normal((400, 8)).round(3), rng.standard_normal((5, 8)).round(3)
    metadata = [{"half": i % 2} for i in range(400)]
    settings = {"m": 4} if "pq" in name else {}
    direct = VectorForge.create(8)
    direct.insert(np.arange(400), vectors, metadata)
    direct.build(name, **settings)
    client.post("/collections", json={"name": "c", "dim": 8})
    body = {"vectors": vectors.tolist(), "metadata": metadata}
    assert client.post("/collections/c/vectors", json=body).status_code == 201
    built = client.post("/collections/c/build", json={"index": name, "settings": settings})
    assert (built.status_code, built.json()["index"], built.json()["vectors"]) == (200, name, 400)
    for query in queries:
        for where in (None, {"half": 1}):
            body = {"vector": query.tolist(), "k": 7, "where": where}
            got = hits(client.post("/collections/c/search", json=body))
            assert got == [tuple(hit) for hit in direct.search(query, 7, where=where)]


def test_the_docs_page_describes_every_address(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    one = "/collections/{name}"
    assert set(paths) == {"/collections", one} | {
        f"{one}/{action}" for action in ("vectors", "delete", "search", "build", "save")
    }


# --- saving ----------------------------------------------------------------------------------


def test_only_save_writes_to_the_disk(papers, tmp_path):
    assert list(tmp_path.iterdir()) == []
    assert papers.get("/collections/papers").json()["unsaved_changes"] is True
    saved = papers.post("/collections/papers/save")
    assert (saved.status_code, saved.json()["unsaved_changes"]) == (200, False)
    assert [entry.name for entry in tmp_path.iterdir()] == ["papers"]
    for path, body in (
        ("vectors", {"vectors": [[9, 9]]}),
        ("delete", {"ids": [10]}),
        ("build", {"index": "hnsw"}),
    ):
        papers.post("/collections/papers/save")
        assert papers.post(f"/collections/papers/{path}", json=body).is_success
        assert papers.get("/collections/papers").json()["unsaved_changes"] is True


def test_a_refused_change_is_no_unsaved_change(papers):
    papers.post("/collections/papers/save")
    assert papers.post("/collections/papers/delete", json={"ids": [99]}).status_code == 400
    assert papers.get("/collections/papers").json()["unsaved_changes"] is False


def test_a_new_server_finds_what_was_saved(papers, tmp_path):
    papers.post("/collections/papers/build", json={"index": "hnsw"})
    body = {"vector": [1, 1], "where": {"year": {"gte": 2020}}}
    before = papers.post("/collections/papers/search", json=body).json()
    papers.post("/collections/papers/save")
    papers.post("/collections/papers/vectors", json={"vectors": [[1, 1]]})  # never saved
    again = TestClient(create_app(tmp_path))
    assert again.get("/collections").json() == {"collections": ["papers"]}
    assert again.post("/collections/papers/search", json=body).json() == before
    assert VectorForge.load(tmp_path / "papers").info()["index"] == "hnsw"  # for the CLI too


def test_unsaved_collections_are_named_when_the_server_stops(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, "uvicorn.error"), TestClient(create_app(tmp_path)) as c:
        for name in ("kept", "lost"):
            c.post("/collections", json={"name": name, "dim": 2})
        c.post("/collections/kept/save")
        assert not caplog.messages
    assert caplog.messages == ["changes that were never saved are lost now: lost"]


def test_what_the_server_finds_at_the_start(tmp_path):
    """Collections, also one whose save was interrupted between its two renames; nothing else."""
    for name in ("good", "halfway", "my.papers"):
        VectorForge.create(2).save(tmp_path / name)
    (tmp_path / "halfway").rename(tmp_path / ".halfway.vectorforge-old")
    (tmp_path / "photos").mkdir()
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.warns(UserWarning, match="interrupted"):
        client = TestClient(create_app(tmp_path))
    assert client.get("/collections").json() == {"collections": ["good", "halfway", "my.papers"]}
    # A folder that is no collection is not replaced by one.
    assert client.post("/collections", json={"name": "photos", "dim": 2}).status_code == 409


def test_a_damaged_collection_stops_the_server(tmp_path):
    VectorForge.create(2).save(tmp_path / "papers")
    (tmp_path / "papers" / HEADER).write_text("{")
    with pytest.raises(IndexFileError, match="papers"):
        create_app(tmp_path)


def test_a_full_disk_is_reported_and_the_changes_stay_unsaved(papers, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(VectorForge, "save", full)
    answer = papers.post("/collections/papers/save")
    assert answer.status_code == 500 and "No space left" in answer.json()["detail"]
    assert papers.get("/collections/papers").json()["unsaved_changes"] is True


# --- bad input: a clear 4xx, never a 500 ---------------------------------------------------------

SEARCH, INSERT = "/collections/papers/search", "/collections/papers/vectors"
NINES = "9" * 5_000  # Python refuses to read whole numbers this long


@pytest.mark.parametrize(
    "path, body, status, message",
    [
        # numbers that are none: json.dumps writes them as NaN and Infinity, and Python reads them
        (SEARCH, '{"vector": [NaN, 1]}', 422, "vector.0: Input should be a finite number"),
        (SEARCH, '{"vector": [1, Infinity]}', 422, "vector.1: Input should be a finite number"),
        (SEARCH, '{"vector": [1, -Infinity]}', 422, "vector.1: Input should be a finite number"),
        (SEARCH, '{"vector": [1, 1e999]}', 422, "vector.1: Input should be a finite number"),
        (INSERT, '{"vectors": [[1, 1], [1, NaN]]}', 422, "vectors.1.1: Input should be a finite"),
        (INSERT, '{"vectors": [[Infinity, 1]]}', 422, "vectors.0.0: Input should be a finite"),
        (SEARCH, '{"vector": [1, 1], "k": NaN}', 422, "k: "),
        (SEARCH, '{"vector": [1, 1], "where": {"year": NaN}}', 400, "a value must be"),
        (INSERT, '{"vectors": [[1, 1]], "metadata": [{"year": Infinity}]}', 400, "'year' of id 15"),
        # too large for float32, or for what is computed from it
        (SEARCH, '{"vector": [1, 1e300]}', 400, "too large for float32"),
        (INSERT, '{"vectors": [[1, 1e300]]}', 400, "too large for float32"),
        (SEARCH, '{"vector": [1, 1e30]}', 400, "a distance is too large"),
        (SEARCH, f'{{"vector": [1, {NINES[:400]}]}}', 422, "vector.1"),
        (SEARCH, f'{{"vector": [1, {NINES}]}}', 400, "error parsing"),
        # wrong dimension
        (SEARCH, '{"vector": [1]}', 400, "the vector has 1 numbers, but this collection has 2"),
        (SEARCH, '{"vector": []}', 422, "vector: "),
        (INSERT, '{"vectors": [[1, 1], [1, 1, 1]]}', 400, "vector 1 has 3 numbers"),
        (INSERT, '{"vectors": []}', 422, "vectors: "),
        # k
        (SEARCH, '{"vector": [1, 1], "k": 1001}', 422, "k: Input should be less than or equal"),
        (SEARCH, f'{{"vector": [1, 1], "k": {10**18}}}', 422, "k: Input should be less than"),
        (SEARCH, f'{{"vector": [1, 1], "k": {10**30}}}', 422, "k: Input should be less than"),
        (SEARCH, '{"vector": [1, 1], "k": 0}', 422, "k: Input should be greater than"),
        (SEARCH, '{"vector": [1, 1], "k": -1}', 422, "k: Input should be greater than"),
        (SEARCH, '{"vector": [1, 1], "k": "5"}', 422, "k: Input should be a valid integer"),
        (SEARCH, '{"vector": [1, 1], "k": 2.5}', 422, "k: Input should be a valid integer"),
        (SEARCH, '{"vector": [1, 1], "k": true}', 422, "k: Input should be a valid integer"),
        # too many
        (INSERT, {"vectors": [[1, 1]] * (MAX_BATCH + 1)}, 422, "vectors: List should have at most"),
        (INSERT, {"vectors": [[1] * (MAX_DIM + 1)]}, 422, "vectors.0: List should have at most"),
        ("/collections/papers/delete", {"ids": [*range(MAX_BATCH + 1)]}, 422, "ids: List should"),
        # ids and metadata
        (INSERT, {"vectors": [[1, 1]], "ids": [10]}, 400, "already in the store"),
        (INSERT, {"vectors": [[1, 1]] * 2, "ids": [7, 7]}, 400, "more than once in this batch"),
        (INSERT, {"vectors": [[1, 1]], "ids": [-1]}, 422, "ids.0: "),
        (INSERT, {"vectors": [[1, 1]], "ids": [2**63]}, 422, "ids.0: "),
        (INSERT, {"vectors": [[1, 1]], "ids": [1, 2]}, 400, "ids"),
        (INSERT, {"vectors": [[1, 1]], "metadata": [{}, {}]}, 400, "one dict for each"),
        (INSERT, {"vectors": [[1, 1]], "metadata": [{"a": [1]}]}, 400, "a value must be"),
        (INSERT, '{"vectors": [[1, 1]], "metadata": [{"a": "\\ud800"}]}', 400, "encode"),
        ("/collections/papers/delete", {"ids": [99]}, 400, "99"),
        # forms
        (SEARCH, {"vector": [1, 1], "were": {"year": 2020}}, 422, "were: Extra inputs"),
        (SEARCH, {"vector": [1, 1], "where": {"year": {"near": 1}}}, 400, "unknown comparison"),
        (SEARCH, {"vector": "1, 1"}, 422, "vector: "),
        (SEARCH, {"k": 3}, 422, "vector: Field required"),
        (SEARCH, '{"vector": [1, 1', 422, "this is no JSON: Expecting ',' delimiter at character"),
        (SEARCH, "", 422, "send a JSON object"),
        (SEARCH, "[]", 422, "send a JSON object"),
        (SEARCH, "[" * 100_000, 400, "error parsing"),
        (SEARCH, b'{"vector": [1, 1], "where": {"a": "\xff"}}', 400, "error parsing"),
        # building
        ("/collections/papers/build", {"index": "faiss"}, 400, "unknown index 'faiss'"),
        ("/collections/papers/build", {"index": "ivf", "settings": {"m": 3}}, 400, "no setting 'm'"),
        ("/collections/papers/build", {"index": "ivf", "settings": {"index": 3}}, 400, "'index'"),
        ("/collections/papers/build", {"index": "ivf", "settings": {"n_threads": 3}}, 400, "'n_th"),
        ("/collections/papers/build", {"index": "hnsw", "settings": {"m": 1}}, 400, "M must be"),
        ("/collections/papers/build", {"index": "pq"}, 400, "m must divide dim"),
        # creating
        ("/collections", {"name": "x", "dim": 0}, 422, "dim: "),
        ("/collections", {"name": "x", "dim": 10**9}, 422, "dim: "),
        ("/collections", {"name": "x", "dim": 3, "metric": "manhattan"}, 400, "metric"),
        ("/collections", {"name": "x", "dim": 3, "settings": {"dim": 3}}, 400, "no setting 'dim'"),
    ],
)  # fmt: skip
def test_bad_input_gets_a_clear_4xx(papers, path, body, status, message):
    content = json.dumps(body) if isinstance(body, dict) else body
    before = papers.get("/collections/papers").json()
    answer = papers.post(path, content=content, headers=JSON)
    assert answer.status_code == status, answer.text
    detail = answer.json()["detail"]
    assert message in detail
    assert len(detail) < 300  # one sentence, and not the whole input again
    assert papers.get("/collections/papers").json() == before  # nothing has changed
    assert len(hits(papers.post(SEARCH, json={"vector": [1, 1]}))) == 5


@pytest.mark.parametrize(
    "name", ["../secret", "..", ".", ".hidden", "a/b", "a\\b", "", "a\n", "a b", "ü", "x" * 65]
)
def test_a_name_cannot_lead_out_of_the_folder(client, tmp_path, name):
    answer = client.post("/collections", json={"name": name, "dim": 2})
    assert answer.status_code == 422 and answer.json()["detail"].startswith("name: ")
    assert list(tmp_path.iterdir()) == [] and client.get("/collections").json()["collections"] == []


def test_an_unknown_collection_is_a_404_everywhere(client):
    for path, body in (
        ("vectors", {"vectors": [[1]]}),
        ("delete", {"ids": [1]}),
        ("search", {"vector": [1]}),
        ("build", {"index": "hnsw"}),
        ("save", None),
    ):
        answer = client.post(f"/collections/nope/{path}", json=body)
        assert (answer.status_code, answer.json()["detail"]) == (404, "there is no collection 'nope'")
    assert client.get("/collections/nope").status_code == 404


def test_a_name_is_used_once(papers):
    answer = papers.post("/collections", json={"name": "papers", "dim": 3})
    assert (answer.status_code, answer.json()["detail"]) == (409, "'papers' exists already")
    assert papers.get("/collections/papers").json()["vectors"] == 5


def test_a_request_without_a_json_header_is_told_so(papers):
    answer = papers.post(SEARCH, content='{"vector": [1, 1]}')
    assert answer.status_code == 422 and "Content-Type: application/json" in answer.json()["detail"]


def test_a_huge_request_is_refused_before_it_is_read(papers):
    answer = papers.post(INSERT, content=b" " * (api.MAX_BYTES + 1), headers=JSON)
    assert answer.status_code == 413


def test_our_own_bugs_are_not_blamed_on_the_client(tmp_path, monkeypatch):
    """A 500, and not a 400 with a strange message."""
    client = TestClient(create_app(tmp_path), raise_server_exceptions=False)
    client.post("/collections", json={"name": "c", "dim": 1})
    monkeypatch.setattr(VectorForge, "search", lambda *_, **__: 1 / 0)
    assert client.post("/collections/c/search", json={"vector": [1]}).status_code == 500


# --- many requests at once, on a real server ---------------------------------------------------------


class Server:
    """Uvicorn in a thread, on a free port. `ask` can be called from any number of threads."""

    def __init__(self, folder, **options):
        config = uvicorn.Config(create_app(folder, **options), port=0, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        while not self._server.started:
            time.sleep(0.005)
        self.port = self._server.servers[0].sockets[0].getsockname()[1]

    def ask(self, method, path, body=None):
        """(status, answer, headers). A new connection each time, as from many clients."""
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=LONG)
        try:
            connection.request(method, path, None if body is None else json.dumps(body), JSON)
            answer = connection.getresponse()
            return answer.status, json.loads(answer.read()), answer.headers
        finally:
            connection.close()

    def post(self, path, body=None):
        status, answer, _ = self.ask("POST", f"/collections/{path}", body)
        return status, answer

    def stop(self):
        self._server.should_exit = True
        self._thread.join(LONG)
        assert not self._thread.is_alive()


@pytest.fixture
def server(tmp_path):
    """Two collections of 300 vectors, a and b."""
    server = Server(tmp_path)
    vectors = np.random.default_rng(0).standard_normal((300, 4)).round(3).tolist()
    for name in "ab":
        assert server.ask("POST", "/collections", {"name": name, "dim": 4})[0] == 201
        assert server.post(f"{name}/vectors", {"vectors": vectors})[0] == 201
    yield server
    server.stop()


class Stop:
    """Makes a method of the engine wait in the middle until the test lets it go on."""

    def __init__(self, monkeypatch, method):
        self.reached, self.go_on = threading.Event(), threading.Event()
        original = getattr(VectorForge, method)

        def stopping(engine, *args, **kwargs):
            self.reached.set()
            assert self.go_on.wait(LONG)
            return original(engine, *args, **kwargs)

        monkeypatch.setattr(VectorForge, method, stopping)


QUERY = {"vector": [0, 0, 0, 0], "k": 5}


def test_changes_leave_threads_for_searches():
    """The numbers this rests on: FastAPI has 40 threads, and changes can hold only some."""

    async def threads():
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert anyio.run(threads) == 40
    assert MAX_CHANGES < 40 / 2


def test_fifty_inserts_during_a_build(server, monkeypatch):
    """They are refused at once, with a clear error. Meanwhile searches work, also 50 at a time."""
    build = Stop(monkeypatch, "rebuilt")
    with ThreadPoolExecutor(51) as pool:
        building = pool.submit(server.post, "a/build", {"index": "hnsw"})
        assert build.reached.wait(LONG)
        assert server.ask("GET", "/collections/a")[1]["building"] is True

        body = {"vectors": [[1, 1, 1, 1]]}
        inserts = [pool.submit(server.ask, "POST", "/collections/a/vectors", body)
                   for _ in range(50)]  # fmt: skip
        reasons = set()
        for insert in inserts:
            status, answer, headers = insert.result(LONG)
            assert (status, headers["Retry-After"]) == (503, "1")
            reasons.add(answer["detail"].partition(",")[0])
        assert "a build of hnsw is running" in reasons
        assert reasons <= {  # the second one if more than 16 arrive at the same moment
            "a build of hnsw is running",
            f"{MAX_CHANGES} changes are running or waiting already",
        }
        for path, more in (("delete", {"ids": [1]}), ("save", None), ("build", {"index": "ivf"})):
            assert server.post(f"a/{path}", more)[0] == 503

        for search in [pool.submit(server.post, "a/search", QUERY) for _ in range(50)]:
            status, answer = search.result(LONG)
            assert status == 200 and len(answer["hits"]) == 5
        assert server.post("b/vectors", body)[0] == 201  # only `a` is being built
        assert not building.done()

        build.go_on.set()
        status, info = building.result(LONG)
    assert (status, info["index"], info["vectors"]) == (200, "hnsw", 300)
    assert server.post("a/vectors", body) == (201, {"ids": [300]})  # open again


def test_fifty_inserts_that_wait_for_a_slow_one(server, monkeypatch):
    """No build here: they may wait, but only as many as leave threads for the searches."""
    slow = Stop(monkeypatch, "insert")
    body = {"vectors": [[1, 1, 1, 1]]}
    with ThreadPoolExecutor(60) as pool:
        inserts = [pool.submit(server.post, "a/vectors", body) for _ in range(51)]
        assert slow.reached.wait(LONG)
        deadline = time.monotonic() + LONG
        while sum(insert.done() for insert in inserts) < 51 - MAX_CHANGES:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        refused = [insert.result() for insert in inserts if insert.done()]
        assert all(status == 503 for status, _ in refused)
        assert f"{MAX_CHANGES} changes are running or waiting" in refused[0][1]["detail"]
        # Searches in `a` wait for the insert. They hold no search place, so `b` is not affected.
        waiting = [pool.submit(server.post, "a/search", QUERY) for _ in range(8)]
        time.sleep(0.1)
        assert not any(search.done() for search in waiting)
        assert server.post("b/search", QUERY)[0] == 200
        slow.go_on.set()
        assert all(search.result(LONG)[0] == 200 for search in waiting)
        assert sum(insert.result(LONG)[0] == 201 for insert in inserts) == MAX_CHANGES
    assert server.ask("GET", "/collections/a")[1]["vectors"] == 300 + MAX_CHANGES


def test_no_more_searches_at_once_than_places(tmp_path, monkeypatch):
    server = Server(tmp_path, search_threads=2)
    server.ask("POST", "/collections", {"name": "a", "dim": 1})
    now, most, lock = 0, 0, threading.Lock()

    def slow_search(*_, **__):
        nonlocal now, most
        with lock:
            now += 1
            most = max(most, now)
        time.sleep(0.02)
        with lock:
            now -= 1
        return []

    monkeypatch.setattr(VectorForge, "search", slow_search)
    with ThreadPoolExecutor(12) as pool:
        for search in [pool.submit(server.post, "a/search", {"vector": [1]}) for _ in range(12)]:
            assert search.result(LONG)[0] == 200
    server.stop()
    assert most == 2


def test_a_search_sees_all_of_an_insert_or_nothing(server):
    """Each batch is ten equal vectors at a place of its own, so a search there finds 0 or 10 of
    them at distance 0, never 3. The index is HNSW, where a half-linked node would do harm."""
    assert server.post("a/build", {"index": "hnsw"})[0] == 200
    batches = 60
    place = [[100.0 + i, 0, 0, 0] for i in range(batches)]
    done, wrong, seen = threading.Event(), [], set()

    def insert():
        for i in range(batches):
            body = {"vectors": [place[i]] * 10, "metadata": [{"batch": i}] * 10}
            assert server.post("a/vectors", body)[0] == 201
        done.set()

    def search(number):
        rng = np.random.default_rng(number)
        while not done.is_set():
            i = int(rng.integers(batches))
            where = {"batch": i} if rng.random() < 0.5 else None
            status, answer = server.post("a/search", {"vector": place[i], "k": 10, "where": where})
            exact = [hit for hit in answer["hits"] if hit["distance"] == 0]
            seen.add(len(exact))
            if status != 200 or len(exact) not in (0, 10):
                wrong.append((status, len(exact)))
            if any(hit["metadata"] != {"batch": i} for hit in exact):
                wrong.append("metadata")

    with ThreadPoolExecutor(5) as pool:
        for job in [pool.submit(insert), *(pool.submit(search, n) for n in range(4))]:
            job.result(LONG)
    assert not wrong
    assert seen == {0, 10}  # both really happened


def test_inserts_at_once_never_get_the_same_ids(server):
    body = {"vectors": [[1, 1, 1, 1]] * 5}
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: server.post("a/vectors", body), range(40)))
    ids = [i for status, answer in answers if status == 201 for i in answer["ids"]]
    assert sorted(ids) == list(range(300, 300 + len(ids)))
    assert len(ids) >= 5 * MAX_CHANGES


def test_a_name_is_created_once(server):
    with ThreadPoolExecutor(8) as pool:
        body = {"name": "new", "dim": 2}
        answers = list(pool.map(lambda _: server.ask("POST", "/collections", body)[0], range(16)))
    assert sorted(answers) == [201] + [409] * 15


@pytest.mark.parametrize("places", [1, 4])
def test_everything_at_once_never_gets_stuck(tmp_path, places):
    """Searches, inserts, deletes, builds, saves and infos from 50 clients (more than there are
    threads) on two collections. If two of them ever waited for each other, a request would run
    into its timeout."""
    server = Server(tmp_path, search_threads=places)
    rng = np.random.default_rng(1)
    start = rng.standard_normal((200, 4)).round(3).tolist()
    for name in "ab":
        server.ask("POST", "/collections", {"name": name, "dim": 4})
        assert server.post(f"{name}/vectors", {"vectors": start})[0] == 201
    inserted, deleted, counts = {"a": 0, "b": 0}, {"a": 0, "b": 0}, {}
    lock, stop = threading.Lock(), time.monotonic() + 3

    def work(number):
        rng = np.random.default_rng(number)
        while time.monotonic() < stop:
            name = "ab"[int(rng.integers(2))]
            action = rng.choice(
                ["search", "vectors", "delete", "build", "save", "info"],
                p=[0.5, 0.2, 0.1, 0.05, 0.05, 0.1],
            )
            vector = rng.standard_normal(4).round(3).tolist()
            if action == "info":
                status, answer, _ = server.ask("GET", f"/collections/{name}")
            else:
                body = {
                    "search": {"vector": vector, "k": 5},
                    "vectors": {"vectors": [vector] * 3},
                    "build": {"index": str(rng.choice(["hnsw", "ivf", "flat", "lsh"]))},
                    "delete": None,
                    "save": None,
                }[action]
                if action == "delete":  # only what this client has inserted: nobody else deletes it
                    status, answer = server.post(f"{name}/vectors", {"vectors": [vector] * 2})
                    if status == 201:
                        with lock:
                            inserted[name] += 2
                        body = answer
                        status, answer = server.post(f"{name}/delete", body)
                        if status == 200:
                            with lock:
                                deleted[name] += 2
                else:
                    status, answer = server.post(f"{name}/{action}", body)
            assert status in (200, 201, 503), (action, status, answer)
            assert status != 503 or action not in ("search", "info")
            if action == "search":
                assert len(answer["hits"]) == 5
            with lock:
                counts[action, status] = counts.get((action, status), 0) + 1
                if action == "vectors" and status == 201:
                    inserted[name] += 3

    with ThreadPoolExecutor(50) as pool:
        for client in [pool.submit(work, number) for number in range(50)]:
            client.result(LONG)
    done = {action for action, status in counts if status < 300}
    assert done == {"search", "vectors", "delete", "build", "save", "info"}
    for name in "ab":  # nothing was lost, although changes, builds and saves were mixed
        expected = 200 + inserted[name] - deleted[name]
        assert server.ask("GET", f"/collections/{name}")[1]["vectors"] == expected
        assert server.post(f"{name}/save")[0] == 200
        assert len(VectorForge.load(tmp_path / name)) == expected
    server.stop()


# --- the warm-up ---------------------------------------------------------------------------------------


def test_after_the_warm_up_nothing_is_compiled():
    """Numba compiles a function again for every new kind of argument. After the warm-up, every
    index with every storage and metric, new or loaded, must find what it needs. In a process of
    its own, because the tests before this one have compiled things too."""
    pytest.importorskip("numba")
    code = """
import tempfile
import numpy as np
from vectorforge.api import warm_up
from vectorforge.engine import VectorForge
from vectorforge.indexes import flat, hnsw_fast, pq_fast
from vectorforge import quantize

def compiled():
    return {f"{module.__name__}.{name}": len(function.signatures)
            for module in (flat, hnsw_fast, pq_fast, quantize)
            for name, function in vars(module).items() if hasattr(function, "signatures")}

warm_up()
before = compiled()
used = {name.rpartition(".")[2] for name, count in before.items() if count}
assert used >= {"insert_node", "search_rows", "unlink", "code_dots", "table_sums"}, used
rng = np.random.default_rng(1)
X = rng.standard_normal((400, 16)).astype(np.float32)
kinds = [("flat", {}), ("flat", {"storage": "int8"}), ("ivf", {}), ("ivf", {"storage": "int8"}),
         ("hnsw", {}), ("hnsw", {"storage": "int8"}), ("hnsw", {"selection": "simple"}),
         ("lsh", {}), ("pq", {"m": 4}), ("ivfpq", {"m": 4}),
         ("ivfpq", {"m": 4, "storage": "float32"}), ("ivfpq", {"m": 4, "storage": "none"})]
for metric in ("l2", "cosine", "dot"):
    for index, settings in kinds:
        first = VectorForge.create(16, metric)
        first.insert(np.arange(400), X, [{"half": i % 2} for i in range(400)])
        first.build(index, **settings)
        with tempfile.TemporaryDirectory() as folder:
            first.save(folder + "/c")
            for engine in (first, VectorForge.load(folder + "/c")):
                engine.search(X[0].tolist(), 5)
                engine.search(X[0], 5, where={"half": 1})
                engine.delete([3, 4])
                engine.insert([500, 501], X[:2].tolist())
                engine.search(X[0], 5)
        new = {name: count for name, count in compiled().items() if count != before[name]}
        assert not new, (metric, index, settings, new)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
