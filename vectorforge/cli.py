"""Command line: `vectorforge search ...`. The full CLI (create, insert, build, info) is step 28."""

import time
from pathlib import Path
from typing import Annotated, NoReturn

import numpy as np
import typer

from vectorforge.engine import VectorForge

app = typer.Typer(no_args_is_help=True, add_completion=False)

# What the printed distance means for each metric (all follow smaller = closer).
_DISTANCE_NAMES = {"l2": "squared Euclidean", "cosine": "1 - cosine", "dot": "minus dot product"}


@app.callback()
def main() -> None:
    """VectorForge: a vector search engine built from scratch."""
    # Having a callback makes `search` a sub-command (`vectorforge search ...`) even while it
    # is the only command, so adding more commands later does not change how it is called.


def _fail(message: str) -> NoReturn:
    """Print an error for the user (not a traceback) and exit with code 1."""
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=1)


def _load_npy(path: Path) -> np.ndarray:
    """Read a .npy file. allow_pickle=False: a pickled file could run any code when loaded."""
    try:
        array = np.load(path, allow_pickle=False)
    except (ValueError, OSError) as err:
        _fail(f"cannot read {path}: {err}")
    if not isinstance(array, np.ndarray):  # np.load returns an NpzFile for .npz archives
        _fail(f"{path} is not a .npy file")
    return array


def _parse_query(text: str) -> np.ndarray:
    """'1, 2.5,-3' -> array([1. , 2.5, -3.])"""
    try:
        return np.array([float(part) for part in text.split(",")], dtype=np.float32)
    except ValueError:
        _fail(f"--query must be numbers separated by commas, got {text!r}")


@app.command()
def search(
    data: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, metavar="DATA", help="A .npy file of shape (N, D)."
        ),
    ],
    query: Annotated[str, typer.Option("--query", "-q", help='Query vector, e.g. "1,1".')],
    k: Annotated[int, typer.Option("--k", "-k", min=1, help="Number of neighbours.")] = 5,
    metric: Annotated[str, typer.Option(help="l2, cosine or dot.")] = "l2",
    ids: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="A .npy file of N integer ids."),
    ] = None,
) -> None:
    """Find the k vectors in DATA nearest to --query (exact brute-force search).

    Ids are the row numbers 0..N-1 unless --ids is given.
    The index is rebuilt from DATA on every call. Searching a saved index comes with the full
    CLI (step 28).
    """
    vectors = _load_npy(data)
    if vectors.ndim != 2:
        _fail(f"{data} must hold a 2-D array (N, D), got shape {vectors.shape}")
    n, dim = vectors.shape
    id_array = _load_npy(ids) if ids is not None else np.arange(n)
    q = _parse_query(query)
    if len(q) != dim:
        _fail(f"--query has {len(q)} numbers but the vectors in {data} have {dim}")

    try:
        engine = VectorForge.create(dim, metric)
        engine.insert(id_array, vectors)
        start = time.perf_counter()
        hits = engine.search(q, k)
        elapsed_ms = (time.perf_counter() - start) * 1e3
    except ValueError as err:  # bad metric, bad ids, NaN in the data, ...
        _fail(str(err))

    typer.echo(f"{n} vectors, D = {dim}, metric {metric}: exact search in {elapsed_ms:.2f} ms")
    width = max([len("id")] + [len(str(hit.id)) for hit in hits])
    typer.echo(f"{'rank':>4}  {'id':>{width}}  distance ({_DISTANCE_NAMES[metric]})")
    for rank, hit in enumerate(hits, start=1):
        typer.echo(f"{rank:>4}  {hit.id:>{width}}  {hit.distance:.4f}")
