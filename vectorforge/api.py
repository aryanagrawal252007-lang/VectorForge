"""REST API: one program that keeps collections in memory and answers over HTTP.

    vectorforge serve --data FOLDER         then open http://127.0.0.1:8000/docs

    GET  /collections                       their names
    POST /collections                       a new, empty one
    GET  /collections/{name}                what it holds
    POST /collections/{name}/vectors        insert many, with metadata
    POST /collections/{name}/delete         delete vectors by id
    POST /collections/{name}/search         the k nearest, with a filter if wanted
    POST /collections/{name}/build          put them behind another index
    POST /collections/{name}/save           write it to FOLDER/{name}

Why a server: a command of the CLI spends most of its time on starting (0.44 s for an HNSW search
of 0.2 ms). Here that happens once.

Who may do what at the same time, for one collection:

                    searches, info     insert, delete      build, save
    search, info    yes                wait                yes
    insert, delete  wait               one at a time       refused during a build, wait for a save

Order of the locks. Everybody takes them from left to right and never goes back:

    search          read side of the lock -> a search place
    insert, delete  a change place -> the gate -> write side of the lock
    build, save     a change place -> the gate

A deadlock needs a circle: A waits for B, and B for A. There is none here. Whoever has a search
place has everything it needs, so it ends and gives the place back. So every reader ends, then the
writer gets in and ends, then the next change passes the gate. Nobody who holds a place or the lock
ever goes back to the gate.

The search place comes last because it is scarce (4 for the whole server). Taken first, four
searches that wait for an insert into one collection would stop the searches in all others.

Threads: FastAPI runs each function below in one of 40 threads, and a request that waits keeps its
thread. If changes could fill all 40, no search could start. So at most 16 are let in, and during a
build changes are refused at once. One process only: a second one would have its own copy of every
collection, and the copies would drift apart.

Status codes: 200 and 201 fine; 400 the engine refused it; 404 no such collection; 409 the name is
taken; 413 more than 50 MB; 422 the request has the wrong form; 503 not at the moment, try again.
500 is a bug of ours, or the disk. The answer is then {"detail": "one sentence"}, except for 413 and
bugs, which are plain text.

No passwords: `vectorforge serve` listens on this computer only.
"""

import functools
import logging
import math
import re
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path as FolderPath
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, FailFast, Field, FiniteFloat

from vectorforge.engine import VectorForge, check_settings
from vectorforge.locks import Busy, ChangeGate, ReadWriteLock
from vectorforge.persistence import HEADER

MAX_BATCH = 1_000  # vectors per request. While the server reads the JSON, nobody else is served
MAX_K = 1_000
MAX_DIM = 65_536
MAX_BYTES = 50_000_000  # of one request: enough for 1,000 vectors of 2,000 numbers
MAX_CHANGES = 16  # running or waiting, of the 40 threads. The other 24 are left for searches

_log = logging.getLogger("uvicorn.error")  # Uvicorn's own messages, not only errors

# --- what a request looks like -----------------------------------------------------------
#
# Pydantic checks each request against these classes before our code runs. strict: "10" is no
# number, and neither is true. extra="forbid": with a typo like "were" instead of "where" a search
# would otherwise ignore the filter and nobody would notice.


class _Request(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


# A name becomes a folder's name, so it must not lead anywhere else: no "/" and no "." in front.
_NAME = r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}"
Name = Annotated[str, Field(pattern=f"^{_NAME}$", examples=["papers"])]
Id = Annotated[int, Field(ge=0, lt=2**63)]
# FailFast: stop at the first bad number. Otherwise a batch full of NaN gives 128,000 errors.
Vector = Annotated[list[FiniteFloat], FailFast(), Field(min_length=1, max_length=MAX_DIM)]
Settings = Annotated[dict[str, int | str], Field(examples=[{}])]


class NewCollection(_Request):
    name: Name
    dim: Annotated[int, Field(ge=1, le=MAX_DIM, examples=[3])]
    metric: Annotated[str, Field(description="l2, cosine or dot")] = "l2"
    index: Annotated[str, Field(description="flat can be filled at once; see build")] = "flat"
    settings: Settings = {}


class NewVectors(_Request):
    vectors: Annotated[
        list[Vector],
        FailFast(),
        Field(min_length=1, max_length=MAX_BATCH, examples=[[[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]]]),
    ]
    ids: Annotated[
        list[Id] | None, Field(description="without them, the next free ones", examples=[[0, 1]])
    ] = None
    metadata: Annotated[
        list[dict[str, Any]] | None, Field(examples=[[{"year": 2021}, {"year": 2023}]])
    ] = None


class Ids(_Request):
    ids: Annotated[list[Id], Field(min_length=1, max_length=MAX_BATCH, examples=[[1]])]


class Query(_Request):
    vector: Annotated[Vector, Field(examples=[[0.1, 0.2, 0.3]])]
    k: Annotated[int, Field(ge=1, le=MAX_K)] = 10
    where: Annotated[
        dict[str, Any] | None,
        Field(description="conditions on the metadata", examples=[{"year": {"gte": 2020}}]),
    ] = None


class NewIndex(_Request):
    index: Annotated[str, Field(description="flat, ivf, hnsw, lsh, pq or ivfpq", examples=["hnsw"])]
    settings: Settings = {}


# --- what an answer looks like -----------------------------------------------------------


class Names(BaseModel):
    collections: list[str]


class Info(BaseModel):
    name: str
    index: str
    settings: dict[str, int | str]
    storage: str
    dim: int
    metric: str
    vectors: int
    deleted: int
    with_metadata: int
    nbytes: int
    unsaved_changes: bool
    building: bool


class Changed(BaseModel):
    ids: list[int]


class Found(BaseModel):
    id: int
    distance: float  # smaller = more similar, whatever the metric
    metadata: dict[str, Any]


class Hits(BaseModel):
    hits: list[Found]


class Problem(BaseModel):
    detail: str


# --- one collection ----------------------------------------------------------------------


class Served:
    """A collection in memory, with the locks that decide who may use it when (see the top)."""

    def __init__(
        self,
        path: FolderPath,
        engine: VectorForge,
        search_places: threading.BoundedSemaphore,
        change_places: threading.BoundedSemaphore,
        *,
        unsaved: bool,
    ) -> None:
        self.unsaved = unsaved
        self._path = path
        self._engine = engine  # replaced as a whole by build
        self._search_places = search_places  # the same two for all collections of the server
        self._change_places = change_places
        self._lock = ReadWriteLock()
        self._gate = ChangeGate()

    @contextmanager
    def _change(self, long: str | None = None) -> Iterator[None]:
        """Around everything that changes or saves the collection: one at a time, or Busy."""
        if not self._change_places.acquire(blocking=False):
            raise Busy(f"{MAX_CHANGES} changes are running or waiting already")
        try:
            with self._gate.turn(long):
                yield
        finally:
            self._change_places.release()

    def _matrix(self, vectors: Sequence[Sequence[float]]) -> np.ndarray:
        """Lists -> float32 matrix. Outside of any lock: no build changes the dimension."""
        dim = self._engine.dim
        for i, vector in enumerate(vectors):
            if len(vector) != dim:
                which = f"vector {i}" if len(vectors) > 1 else "the vector"
                raise ValueError(f"{which} has {len(vector)} numbers, but this collection has {dim}")
        with np.errstate(over="ignore"):  # 1e300 becomes infinity here, and is refused below
            matrix = np.asarray(vectors, dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("a number is too large for float32 (the most is 3.4e38)")
        return matrix

    def info(self) -> dict[str, Any]:
        with self._lock.read():
            return {
                "name": self._path.name,
                **self._engine.info(),
                "unsaved_changes": self.unsaved,
                "building": self._gate.long is not None,
            }

    def search(self, query: Query) -> list[dict[str, Any]]:
        vector = self._matrix([query.vector])[0]
        with self._lock.read(), self._search_places:
            engine = self._engine  # keep this one: a build may put another in its place
            hits = engine.search(vector, query.k, where=query.where)
            # Still inside, or a delete could take the metadata away before we have read it.
            found = [{**hit._asdict(), "metadata": engine.metadata(hit.id)} for hit in hits]
        if not all(math.isfinite(hit.distance) for hit in hits):  # 1e30 squared
            raise ValueError("a distance is too large for float32; use smaller numbers")
        return found

    def insert(self, new: NewVectors) -> list[int]:
        vectors, ids = self._matrix(new.vectors), new.ids
        with self._change():
            if ids is None:  # nobody else can take the same ones: we are past the gate
                first = self._engine.next_id
                ids = list(range(first, first + len(vectors)))
            with self._lock.write():
                self._engine.insert(ids, vectors, new.metadata)
            self.unsaved = True
        return ids

    def delete(self, ids: list[int]) -> None:
        with self._change():
            with self._lock.write():
                self._engine.delete(ids)
            self.unsaved = True

    def build(self, index: str, settings: dict[str, int | str]) -> None:
        """Searches go on with the old index until the new one is ready.

        The swap needs no write lock. It replaces one name, and a search that runs keeps the engine
        it began with. Nothing changes that one any more: the next insert goes to the new engine,
        and it waits for the write side of the lock first, because they share the metadata.
        """
        check_settings(index, settings)
        with self._change(long=f"a build of {index}"):
            self._engine = self._engine.rebuilt(index, **settings)
            self.unsaved = True

    def save(self) -> None:
        """Only reads the collection, and the gate keeps changes out. So searches may go on."""
        with self._change():
            self._engine.save(self._path)
            self.unsaved = False


# --- all collections ---------------------------------------------------------------------


def saved_collections(folder: FolderPath) -> list[str]:
    """The names of all collections in `folder`, also of one whose last save was interrupted: its
    only good copy then has another name (vectorforge.persistence), and `load` finds it."""
    names = set()
    for header in folder.glob(f"*/{HEADER}"):
        name = header.parent.name
        if interrupted := re.fullmatch(r"\.(.+)\.vectorforge-old", name):
            name = interrupted[1]
        if re.fullmatch(_NAME, name):
            names.add(name)
    return sorted(names)


@functools.cache  # once per process is enough
def warm_up() -> None:
    """Use every compiled loop once, so that no request has to wait for Numba.

    Loading Numba takes a moment. After a fresh install it also compiles everything, which takes
    many seconds, and keeps the result on the disk. It compiles a function once more for every new
    kind of array, so each index that has a kind of its own is in the list. A test looks for gaps.
    """
    vectors = np.random.default_rng(0).standard_normal((300, 8)).astype(np.float32)
    metadata = [{"half": i % 2} for i in range(300)]
    for index, settings in (
        ("hnsw", {}),
        ("hnsw", {"storage": "int8"}),
        ("flat", {"storage": "int8"}),
        ("ivf", {"storage": "int8"}),
        ("pq", {"m": 2}),
        ("ivfpq", {"m": 2}),
    ):
        engine = VectorForge.create(8)
        engine.insert(np.arange(300), vectors, metadata)  # at least 256, or PQ cannot learn
        engine.build(index, **settings)
        engine.delete([0])
        engine.insert(300, vectors[0])
        engine.search(vectors[0])
        engine.search(vectors[0], where={"half": 1})


def create_app(data_dir: str | FolderPath, *, search_threads: int = 4) -> FastAPI:
    """The server for the collections in `data_dir`.

    Everything slow happens here, before the first request: all collections are loaded, and the
    compiled code is warmed up. A damaged collection raises IndexFileError. Better no server than
    one that quietly misses a collection.

    search_threads: how many searches may run at the same time, in all collections together. More
    than the number of fast cores makes each of them much slower (EXPERIMENTS.md, E12).
    """
    folder = FolderPath(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    places = (
        threading.BoundedSemaphore(search_threads),
        threading.BoundedSemaphore(MAX_CHANGES),
    )
    collections = {
        name: Served(folder / name, VectorForge.load(folder / name), *places, unsaved=False)
        for name in saved_collections(folder)
    }
    creating = threading.Lock()  # so that two requests cannot create the same name
    warm_up()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield  # the server runs. What follows happens when it stops
        lost = sorted(name for name, served in collections.items() if served.unsaved)
        if lost:
            _log.warning("changes that were never saved are lost now: %s", ", ".join(lost))

    app = FastAPI(
        title="VectorForge",
        description="A vector search engine built from scratch.",
        lifespan=lifespan,
        max_body_size=MAX_BYTES,
        responses={
            code: {"model": Problem, "description": text}
            for code, text in {
                400: "The engine refused it",
                422: "The request has the wrong form",
            }.items()
        },
    )

    # --- errors ---

    @app.exception_handler(RequestValidationError)
    async def wrong_form(request: Request, error: RequestValidationError) -> JSONResponse:
        """The first problem, in one sentence. FastAPI's own answer repeats the whole input: that
        can be 128,000 numbers, or a NaN, which JSON cannot hold: the 422 would become a 500."""
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"][1:])  # [0] is "body" or "path"
        if first["type"] == "json_invalid":
            text = f"this is no JSON: {first['ctx']['error']} at character {where}"
        elif where:
            text = f"{where}: {first['msg']}"
        else:
            text = "send a JSON object, with the header Content-Type: application/json"
        return JSONResponse({"detail": text}, 422)

    @app.exception_handler(Busy)
    async def busy(_: Request, error: Busy) -> JSONResponse:
        text = f"{error}, and this change was not made. Searches still work. Send it again later."
        return JSONResponse({"detail": text}, 503, headers={"Retry-After": "1"})

    @contextmanager
    def refusals() -> Iterator[None]:
        """Around the engine only, so that a ValueError anywhere else stays a 500: our bug."""
        try:
            yield
        except (ValueError, MemoryError) as error:
            raise HTTPException(400, str(error)) from error

    # --- addresses ---
    #
    # `def` and not `async def`: FastAPI then runs the function in a thread. An async function runs
    # on the event loop, the one thread that talks to all clients, and everybody else would wait.

    def find(name: str) -> Served:
        if name not in collections:
            raise HTTPException(404, f"there is no collection {name!r}")
        return collections[name]

    Which = Annotated[str, Path(description="The collection's name")]
    missing = {404: {"model": Problem, "description": "No such collection"}}
    taken = {409: {"model": Problem, "description": "The name is taken"}}
    changing = missing | {503: {"model": Problem, "description": "A build is running; try later"}}

    @app.get("/collections")
    async def list_collections() -> Names:
        """The names of all collections."""
        # async: it only looks at a dict, and so it answers even when all threads are busy.
        return Names(collections=sorted(collections))

    @app.post("/collections", status_code=201, responses=taken)
    def create_collection(new: NewCollection) -> Info:
        """A new, empty collection. It is only in memory until you save it."""
        with creating, refusals():
            if new.name in collections or (folder / new.name).exists():
                raise HTTPException(409, f"{new.name!r} exists already")
            check_settings(new.index, new.settings)
            engine = VectorForge.create(new.dim, new.metric, new.index, **new.settings)
            served = Served(folder / new.name, engine, *places, unsaved=True)
            collections[new.name] = served
        return Info(**served.info())

    @app.get("/collections/{name}", responses=missing)
    def collection_info(name: Which) -> Info:
        """What the collection holds, how it is indexed, and whether it has unsaved changes."""
        return Info(**find(name).info())

    @app.post("/collections/{name}/vectors", status_code=201, responses=changing)
    def insert_vectors(name: Which, new: NewVectors) -> Changed:
        """Insert up to 1,000 vectors: all of them, or none if anything is wrong."""
        with refusals():
            return Changed(ids=find(name).insert(new))

    @app.post("/collections/{name}/delete", responses=changing)
    def delete_vectors(name: Which, old: Ids) -> Changed:
        """Delete vectors and their metadata: all of them, or none if an id is unknown."""
        with refusals():
            find(name).delete(old.ids)
        return Changed(ids=old.ids)

    # For any other answer than a Response, FastAPI checks it against its class in a second trip to
    # a thread. Here `Hits` has checked it already, and a trip takes longer than an HNSW search.
    @app.post("/collections/{name}/search", responses=missing, response_model=Hits)
    def search(name: Which, query: Query) -> Response:
        """The k nearest vectors, best first. POST and not GET, because a vector is too long for
        an address."""
        with refusals():
            hits = Hits(hits=find(name).search(query))
        return Response(hits.model_dump_json(), media_type="application/json")

    @app.post("/collections/{name}/build", responses=changing)
    def build_index(name: Which, new: NewIndex) -> Info:
        """Put the vectors behind another index. Answers when it is ready; searches go on."""
        with refusals():
            find(name).build(new.index, new.settings)
        return Info(**find(name).info())

    @app.post("/collections/{name}/save", responses=changing)
    def save_collection(name: Which) -> Info:
        """Write the collection to the disk. Until then its changes are only in memory."""
        with refusals():
            try:
                find(name).save()
            except OSError as error:  # a full disk, no permission
                raise HTTPException(500, f"could not save: {error}") from error
        return Info(**find(name).info())

    return app
