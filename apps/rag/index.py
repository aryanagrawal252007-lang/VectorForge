"""The papers in VectorForge: every chunk with its vector, and what an answer needs to cite it.

    python -m apps.rag.index                                  make the collection data/papers
    python -m apps.rag.index --ask "attention mechanism"      find chunks (makes it first if needed)

Everything about a chunk is in its metadata, also the text. So a search needs one folder and one
lookup, and a chunk can never get the text of another one.
"""

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from apps.rag.chunking import Chunk, chunk_paper, token_counter
from apps.rag.corpus import load
from apps.rag.embed import Embedder
from vectorforge.engine import VectorForge

COLLECTION = Path("data/papers")


class Found(NamedTuple):
    similarity: float  # the cosine: 1 is the same direction, 0 is nothing in common
    chunk: dict[str, Any]  # its metadata


def metadata(chunk: Chunk) -> dict[str, str | int]:
    """What is stored with a vector. The names on the left are the ones a filter uses."""
    paper = chunk.paper
    return {
        "arxiv_id": paper.id,
        "title": paper.title,
        "authors": paper.authors,
        "category": paper.category,
        "year": paper.year,
        "published": paper.published,
        "url": paper.url,
        "chunk": chunk.number,
        "of": chunk.of,
        "text": chunk.text,
    }


def make_collection(
    chunks: Sequence[Chunk], vectors: np.ndarray, index: str = "hnsw", **settings: Any
) -> VectorForge:
    """A collection of all chunks, with ids 0, 1, ... in their order.

    First as brute force, then `build`: that works for every index, also for those that have to
    see all vectors before they can store one (IVF, PQ).
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    db = VectorForge.create(dim=vectors.shape[1], metric="cosine")
    db.insert(np.arange(len(chunks)), vectors, metadata=[metadata(chunk) for chunk in chunks])
    if index != "flat" or settings:
        db.build(index, **settings)
    return db


def search(
    db: VectorForge,
    embedder: Embedder,
    question: str,
    k: int = 5,
    where: Mapping[str, Any] | None = None,
) -> list[Found]:
    """The k chunks nearest to the question, best first. O(one search) + embedding the question.

    `where` filters by metadata: {"year": {"gte": 2023}, "category": "cs.CL"}. The engine works
    with distances, where smaller is closer; people get the cosine, where larger is closer.
    """
    if not question.strip():
        raise ValueError("the question is empty")
    hits = db.search(embedder.embed([question])[0], k, where=where)
    return [Found(1 - hit.distance, db.metadata(hit.id)) for hit in hits]


def make(embedder: Embedder, path: Path = COLLECTION) -> VectorForge:
    """Corpus -> chunks -> vectors -> collection, saved. Takes a few minutes, most of it step 3."""
    count = token_counter()
    chunks = [chunk for paper in load() for chunk in chunk_paper(paper, count)]
    print(f"{len(chunks):,} chunks", flush=True)
    start = time.perf_counter()

    def progress(done: int) -> None:
        if done % 1024 == 0 or done == len(chunks):
            print(f"  {done:,} embedded after {time.perf_counter() - start:.0f} s", flush=True)

    vectors = embedder.embed([chunk.embedded for chunk in chunks], progress=progress)
    db = make_collection(chunks, vectors)
    path.parent.mkdir(parents=True, exist_ok=True)
    db.save(path)
    return db


def main() -> None:
    parser = argparse.ArgumentParser(description="Put the papers into VectorForge and ask it.")
    parser.add_argument("--ask", metavar="QUESTION")
    parser.add_argument("-k", type=int, default=5, help="how many chunks to show")
    parser.add_argument("--since", type=int, metavar="YEAR", help="only papers from this year on")
    parser.add_argument("--category", help="only papers with this main category, like cs.CL")
    parser.add_argument("--again", action="store_true", help="make the collection anew")
    parser.add_argument("--collection", type=Path, default=COLLECTION)
    args = parser.parse_args()
    where: dict[str, Any] = {}
    if args.since is not None:
        where["year"] = {"gte": args.since}
    if args.category:
        where["category"] = args.category
    try:
        embedder = Embedder.minilm()
        if args.again or not args.collection.exists():
            db = make(embedder, args.collection)
        else:
            db = VectorForge.load(args.collection)
        print(f"{args.collection}: {db}")
        if args.ask is None:
            return
        for n, (similarity, chunk) in enumerate(search(db, embedder, args.ask, args.k, where), 1):
            part = f", part {chunk['chunk'] + 1} of {chunk['of']}" if chunk["of"] > 1 else ""
            print(f"\n{n}. {chunk['title']}  [{chunk['category']}, {chunk['year']}{part}]")
            print(f"   similarity {similarity:.3f}  {chunk['url']}\n   {chunk['text'][:300]} ...")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None


if __name__ == "__main__":
    main()
