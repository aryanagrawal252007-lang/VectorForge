"""Command line: create, insert, build, search, delete, info, bench and serve.

    vectorforge create papers --dim 128        an empty collection in the folder `papers`
    vectorforge insert papers vectors.npy      add vectors; search works from here on
    vectorforge build papers --index hnsw      a faster index over the same vectors

Every command is a program of its own and forgets everything when it ends. The collection's folder
is therefore its memory: a command loads it, and saves it again if it changed something.

  - Changing anything writes the whole folder: O(ND), however small the change. So insert many
    vectors at a time.
  - `search` and `info` only map the files (mmap), so they read little more than they need. Still,
    starting a program takes much longer than one search. Many queries belong into one --query-file,
    or into Python or the REST API, which load a collection once.
  - A change is saved last and as a whole. If a command fails, the folder is what it was before.
  - One writer at a time. Two inserts at once would both load the old state, and the one that saves
    last would undo the other. Nothing here prevents that. `serve` counts too: do not change a
    collection from here while a server has it open.

Results go to stdout, errors to stderr. Exit code 0: it worked. 1: the input was refused, with one
line that says why. 2: the command itself was written wrongly (Typer's own checks).
"""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

import numpy as np
import typer

from vectorforge.datasets import make_clustered, make_random
from vectorforge.engine import INDEXES, VectorForge, check_settings
from vectorforge.evaluation import add_speedup, evaluate, machine_info
from vectorforge.persistence import IndexFileError, read_header

app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode="markdown")

# What the printed distance means for each metric (all follow smaller = closer).
_DISTANCE_NAMES = {"l2": "squared Euclidean", "cosine": "1 - cosine", "dot": "minus dot product"}
_INDEX_NAMES = ", ".join(INDEXES)


class DataKind(StrEnum):
    """The synthetic datasets of `bench`. Typer lists the values in --help and refuses others."""

    clustered = "clustered"
    random = "random"


# Arguments that several commands share.
Collection = Annotated[
    Path, typer.Argument(metavar="COLLECTION", help="The collection's folder.", show_default=False)
]
Settings = Annotated[
    list[str] | None,
    typer.Option("--set", metavar="NAME=VALUE", help="A setting of the index; can be repeated."),
]


@app.callback()
def main() -> None:
    """VectorForge: a vector search engine built from scratch."""


# --- helpers -----------------------------------------------------------------------------


def _fail(message: str) -> NoReturn:
    """Print an error for the user (not a traceback) and exit with code 1."""
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


@contextmanager
def _friendly_errors() -> Iterator[None]:
    """Show what the engine refuses as one line. ValueError: bad input or a damaged folder.
    RuntimeError: the wrong moment. OSError: the disk. MemoryError: too large for this computer.
    Anything else is a bug of ours, and then the traceback is what we want to see."""
    try:
        yield
    except typer.Exit:  # from _fail. It is a RuntimeError too, and would be reported twice.
        raise
    except (ValueError, RuntimeError, OSError, MemoryError) as err:
        _fail(str(err))


def _load_npy(path: Path) -> np.ndarray:
    """Read a .npy file. allow_pickle=False: a pickled file could run any code when loaded."""
    try:
        array = np.load(path, allow_pickle=False)
    except (ValueError, OSError, EOFError) as err:
        _fail(f"cannot read {path}: {err}")
    if not isinstance(array, np.ndarray):  # np.load returns an NpzFile for .npz archives
        _fail(f"{path} is not a .npy file")
    return array


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line. A text file and not one large JSON list, because then an
    error has a line number, and other tools can write it line by line."""
    records = []
    with _friendly_errors(), open(path, encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as err:
                _fail(f"{path}, line {number}: {err}")
            if not isinstance(record, dict):
                _fail(f"{path}, line {number}: must be an object like {{}}, got {line.strip()}")
            records.append(record)
    return records


def _parse_query(text: str) -> np.ndarray:
    """'1, 2.5,-3' -> array([1. , 2.5, -3.])"""
    try:
        return np.array([float(part) for part in text.split(",")], dtype=np.float32)
    except ValueError:
        _fail(f"--query must be numbers separated by commas, got {text!r}")


def _parse_where(text: str | None) -> dict[str, Any] | None:
    if text is None:
        return None
    try:
        where = json.loads(text)
    except json.JSONDecodeError as err:
        _fail(f"--where must be JSON, for example '{{\"year\": 2023}}': {err}")
    if not isinstance(where, dict):
        _fail(f"--where must be a JSON object, for example '{{\"year\": 2023}}', got {text}")
    return where


def _parse_settings(items: list[str] | None) -> dict[str, int | str]:
    """['m=32', 'storage=int8'] -> {'m': 32, 'storage': 'int8'}

    A whole number becomes an int and everything else stays a text. Which settings exist and which
    values they allow is known to the indexes, and their messages are shown.
    """
    settings: dict[str, int | str] = {}
    for item in items or []:
        name, equals, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not (name and equals and value):
            _fail(f"--set must look like NAME=VALUE, for example nprobe=16, got {item!r}")
        if name in settings:
            _fail(f"--set {name} is given twice")
        try:
            settings[name] = int(value)
        except ValueError:
            settings[name] = value
    return settings


def _vectors(n: int) -> str:
    return "1 vector" if n == 1 else f"{n:,} vectors"


def _bytes(n: int) -> str:
    return f"{n / 1e6:,.1f} MB" if n >= 1e6 else f"{n / 1e3:,.1f} kB"


def _check_free(path: Path) -> None:
    """Refuse to write a new collection over anything. Reading the header also finds a collection
    whose last save was interrupted: its folder is missing for the moment, but it is not lost."""
    try:
        read_header(path)
    except IndexFileError:
        if not path.exists():
            return
    _fail(f"{path} exists already")


def _size_on_disk(path: Path) -> int:
    return sum(file.stat().st_size for file in path.iterdir())


# --- commands that change a collection ---------------------------------------------------


@app.command()
def create(
    collection: Collection,
    dim: Annotated[int, typer.Option(min=1, help="Numbers per vector.", show_default=False)],
    metric: Annotated[str, typer.Option(help="l2, cosine or dot.")] = "l2",
) -> None:
    """Make an empty collection.

    It is searched by brute force, which is exact, until `build` gives it another index.
    """
    with _friendly_errors():
        engine = VectorForge.create(dim, metric)
        _check_free(collection)
        engine.save(collection)
    typer.echo(f"created {collection}: D = {dim}, metric {metric}, empty")


@app.command()
def insert(
    collection: Collection,
    data: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, metavar="DATA", help="A .npy file of shape (N, D)."
        ),
    ],
    ids: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="A .npy file of N whole numbers. Without it: the next free numbers.",
        ),
    ] = None,
    metadata: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help='A text file with N lines like {"year": 2023}.'
        ),
    ] = None,
) -> None:
    """Add vectors, all of them or, if anything is wrong with one, none.

    The whole collection is written again, so one insert of 1,000 vectors is about 1,000 times
    cheaper than 1,000 inserts.
    """
    vectors = _load_npy(data)
    if vectors.ndim != 2:
        _fail(f"{data} must hold a 2-D array (N, D), got shape {vectors.shape}")
    given = None if ids is None else _load_npy(ids)
    records = None if metadata is None else _load_jsonl(metadata)
    with _friendly_errors():
        engine = VectorForge.load(collection)
        if given is None:
            given = np.arange(engine.next_id, engine.next_id + len(vectors))
        engine.insert(given, vectors, records)
        engine.save(collection)
    which = ""
    if len(vectors):
        low, high = given.min(), given.max()
        which = f" (id {low})" if low == high else f" (ids {low} to {high})"
    typer.echo(f"inserted {_vectors(len(vectors))}{which}; {collection} now has {len(engine):,}")


@app.command()
def build(
    collection: Collection,
    index: Annotated[str, typer.Option(help=f"{_INDEX_NAMES}.", show_default=False)],
    settings: Settings = None,
    threads: Annotated[int, typer.Option(min=1, help="Threads, for ivf and ivfpq.")] = 1,
    to: Annotated[
        Path | None,
        typer.Option(help="Write a new collection here and leave the old one as it is."),
    ] = None,
) -> None:
    """Put the vectors behind another index: faster to search, but most are not exact.

    Ids and metadata stay, and later inserts go into the new index. pq, ivfpq and storage=int8 keep
    rounded vectors only, so nothing else can be built from them: use --to to keep the exact ones.
    """
    chosen = _parse_settings(settings)
    with _friendly_errors():
        check_settings(index, chosen)
        if to is not None:
            _check_free(to)
        engine = VectorForge.load(collection)
        start = time.perf_counter()
        engine.build(index, n_threads=threads, **chosen)
        seconds = time.perf_counter() - start
        target = collection if to is None else to
        engine.save(target)
    typer.echo(f"built {index} over {_vectors(len(engine))} in {seconds:.2f} s: {target}")
    if engine.info()["storage"] != "float32" and to is None:
        typer.echo(f"note: {collection} no longer has the exact vectors, so it cannot be built again")


@app.command()
def delete(
    collection: Collection,
    ids: Annotated[list[int], typer.Argument(metavar="ID...", help="One id or several.")],
) -> None:
    """Delete vectors and their metadata, all of these ids or, if one is unknown, none."""
    with _friendly_errors():
        engine = VectorForge.load(collection)
        engine.delete(ids)
        engine.save(collection)
    typer.echo(f"deleted {_vectors(len(ids))}; {collection} now has {len(engine):,}")


# --- commands that only read -------------------------------------------------------------


@app.command()
def search(
    collection: Collection,
    query: Annotated[
        str | None, typer.Option("--query", "-q", help='One query vector, e.g. "1,1".')
    ] = None,
    query_file: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="A .npy file with one query (D,) or several (Q, D)."
        ),
    ] = None,
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="Number of neighbours.")] = 5,
    where: Annotated[
        str | None,
        typer.Option(help='Only vectors with this metadata, e.g. \'{"year": {"gte": 2020}}\'.'),
    ] = None,
    settings: Settings = None,
) -> None:
    """Find the k vectors nearest to each query.

    --set changes how this one search works, for example nprobe=16 (ivf, ivfpq), rerank=1000
    (ivfpq), ef_search=200 (hnsw) or n_probes=9 (lsh): more finds more, and takes longer.
    """
    if (query is None) == (query_file is None):
        _fail("give either --query or --query-file")
    queries = _parse_query(query) if query is not None else _load_npy(query_file)
    if queries.ndim not in (1, 2):
        _fail(f"{query_file} must hold one query (D,) or several (Q, D), got {queries.shape}")
    queries = np.atleast_2d(queries)
    condition, chosen = _parse_where(where), _parse_settings(settings)
    with _friendly_errors():
        engine = VectorForge.load(collection, mmap=True)
        if queries.shape[1] != engine.dim:
            _fail(f"the query has {queries.shape[1]} numbers but the vectors have {engine.dim}")
        engine.set_search(**chosen)
        for warm_up in queries[:1]:
            # The first search also loads compiled code, maps the files and makes the filter. That
            # is the start of this program and not the time of a search, so it is not counted.
            engine.search(warm_up, k, where=condition)
        start = time.perf_counter()
        results = [engine.search(q, k, where=condition) for q in queries]
        elapsed_ms = (time.perf_counter() - start) * 1e3

    about = engine.info()
    many = f"{len(queries)} queries" if len(queries) != 1 else "1 query"
    typer.echo(
        f"{_vectors(about['vectors'])}, D = {engine.dim}, metric {engine.metric}, index "
        f"{about['index']}: {many} in {elapsed_ms:.2f} ms after a warm-up"
    )
    for number, hits in enumerate(results):
        if len(results) > 1:
            typer.echo(f"query {number}")
        records = [engine.metadata(hit.id) for hit in hits]
        width = max([len("id")] + [len(str(hit.id)) for hit in hits])
        title = f"{'rank':>4}  {'id':>{width}}  distance ({_DISTANCE_NAMES[engine.metric]})"
        typer.echo(title + ("  metadata" if any(records) else ""))
        for rank, (hit, record) in enumerate(zip(hits, records, strict=True), start=1):
            text = "  " + json.dumps(record, ensure_ascii=False) if record else ""
            typer.echo(f"{rank:>4}  {hit.id:>{width}}  {hit.distance:.4f}{text}")


@app.command()
def info(collection: Collection) -> None:
    """Show what a collection holds, and how it is indexed."""
    with _friendly_errors():
        engine = VectorForge.load(collection, mmap=True)
        about = engine.info()
        # After an interrupted save the folder is missing, and the engine read the copy next to it.
        on_disk = _bytes(_size_on_disk(collection)) if collection.is_dir() else "save interrupted"
    settings = ", ".join(f"{name}={value}" for name, value in about["settings"].items())
    rows = {
        "index": about["index"] + (f" ({settings})" if settings else ""),
        "storage": about["storage"],
        "metric": about["metric"],
        "dimensions": about["dim"],
        "vectors": f"{about['vectors']:,}",
        "deleted": f"{about['deleted']:,}"
        + (" (still in the files until they are more than 20%)" if about["deleted"] else ""),
        "with metadata": f"{about['with_metadata']:,}",
        "in memory": f"{_bytes(about['nbytes'])} when loaded",
        "on the disk": on_disk,
    }
    for name, value in rows.items():
        typer.echo(f"{name:<14} {value}")


@app.command()
def bench(
    n: Annotated[int, typer.Option("--n", min=100, help="Vectors.")] = 10_000,
    dim: Annotated[int, typer.Option(min=1, help="Numbers per vector.")] = 128,
    data: Annotated[DataKind, typer.Option(help="Synthetic data.")] = DataKind.clustered,
    index: Annotated[
        list[str] | None,
        typer.Option(help=f"{_INDEX_NAMES}; can be repeated. Default: all.", show_default=False),
    ] = None,
    queries: Annotated[int, typer.Option(min=1, help="Queries.")] = 200,
    metric: Annotated[str, typer.Option(help="l2, cosine or dot.")] = "l2",
) -> None:
    """Compare the indexes on synthetic data: recall, time and memory. Needs no files.

    Every index has its default settings. Brute force always runs too: the others are compared with
    it. For steady times set OPENBLAS_NUM_THREADS=1. The scripts in benchmarks/ measure more.
    """
    names = list(dict.fromkeys(["flat", *(index or INDEXES)]))  # flat first, and nothing twice
    make = {DataKind.clustered: make_clustered, DataKind.random: make_random}[data]
    with _friendly_errors():
        indexes = {name: VectorForge.create(dim, metric, name).index for name in names}
        ds = make(n, dim, n_queries=queries, metric=metric)
        typer.echo(f"{n:,} {data.value} vectors, D = {dim}, metric {metric}, {queries} queries, k = 10")
        typer.echo(machine_info())
        typer.echo("index   recall@10  ms per query  speedup  build s  memory MB")
        rows = []
        for name, idx in indexes.items():
            # A small index first, so that no time includes starting Numba's compiled code.
            warm = VectorForge.create(dim, metric, name).index
            warm.build(np.arange(100), ds.vectors[:100])
            warm.search(ds.queries[0], 10)
            rows.append(evaluate(name, idx, ds, k=10, batch_repeats=1))
            r = add_speedup(rows)[-1]
            typer.echo(
                f"{name:<7} {r['recall@10']:9.3f}  {r['mean_ms']:12.3f}  {r['speedup']:6.1f}x"
                f"  {r['build_s']:7.2f}  {r['memory_mb']:9.1f}"
            )


@app.command()
def serve(
    data: Annotated[
        Path, typer.Option(help="The folder with the collections.", show_default=False)
    ],
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8000,
    search_threads: Annotated[
        int, typer.Option(min=1, help="Searches that may run at the same time.")
    ] = 4,
) -> None:
    """Start the REST API: http://127.0.0.1:8000/docs shows and tries all requests.

    It has no passwords, so it listens on this computer only. Changes are in memory until a request
    saves them. Ctrl+C stops it.
    """
    try:
        import uvicorn

        from vectorforge.api import create_app
    except ImportError as err:
        _fail(f"the server needs two more packages: pip install 'vectorforge[api]' ({err})")
    typer.echo("getting ready (the very first start takes some 15 seconds: Numba compiles) ...")
    with _friendly_errors():
        api = create_app(data, search_threads=search_threads)
    uvicorn.run(api, host="127.0.0.1", port=port, access_log=False)
