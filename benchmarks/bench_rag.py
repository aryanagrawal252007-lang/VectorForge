"""Bench (step 32): what embedding costs, and which index suits some 7,000 real text vectors.

Questions:
  1. How long does MiniLM need for a chunk and for a question, and does a larger batch help?
  2. Brute force, IVF or HNSW: build time, search time and recall on vectors of real texts.
  3. How much of the way from a question to its chunks is the search?
  4. Left open by synthetic data: is M = 32 worth it for HNSW (E8)? Does int8 lose more on real
     vectors (E14)? Does PQ need more than 256 training vectors (E15)?

Data: the collection data/papers (python -m apps.rag.index makes it). 300 papers, chosen by seed 0,
are left out of the index, and their titles are the queries. So a query sounds like something a
person would look for, and never finds its own text. D = 384, cosine, k = 10. The true neighbours
are the nearest chunks by exact distance. This measures the index, not whether a chunk answers
the question; step 35 does that.

Searches: one query at a time, one thread, on one performance core. The settings take turns in every
round, and a row holds the median of the rounds. Embedding: 4 threads, unless a row says otherwise.

Run from the repository root:   python benchmarks/bench_rag.py   (about 2 min)
Test the script: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/rag_embedding.csv, rag_indexes.csv and benchmarks/plots/rag.png.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # apps/ is not an installed package

# Same BLAS rule as every bench: one thread, set before NumPy is imported (see EXPERIMENTS.md).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw import QUICK, SEED, TEXT, K, finish, line, performance_cores, pick
from bench_ivf_sweep import load_csv
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from apps.rag.embed import Embedder
from apps.rag.index import COLLECTION
from vectorforge.datasets import Dataset
from vectorforge.engine import VectorForge
from vectorforge.evaluation import (
    build_index,
    ground_truth,
    machine_info,
    recall_at_k,
    save_csv,
    time_queries,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.pq import PQIndex

HELD_OUT = 300
ROUNDS = 2 if QUICK else 7
BATCHES = [1, 8, 32]
EF = [10, 20, 50, 100, 200]
NPROBE = [1, 2, 4, 8, 16, 32]
PQ_BYTES, TRAINING = 48, [256, 1_024, 4_096, 10_240]  # 10,240 is the default: all vectors here


# --- the data ------------------------------------------------------------------------------------


def split(db):
    """(vectors to store, texts of some chunks, titles of the papers that were left out)."""
    chunks = [db.metadata(i) for i in range(len(db))]
    papers = sorted({chunk["arxiv_id"] for chunk in chunks})
    out = set(np.random.default_rng(SEED).choice(papers, HELD_OUT, replace=False).tolist())
    stay = np.array([chunk["arxiv_id"] not in out for chunk in chunks])
    titles = {chunk["arxiv_id"]: chunk["title"] for chunk in chunks if chunk["arxiv_id"] in out}
    texts = [f"{chunk['title']}\n{chunk['text']}" for chunk in chunks]
    return db.index._store.vectors[stay], texts, [titles[paper] for paper in sorted(titles)]


# --- 1. embedding -----------------------------------------------------------------------------------


def embedding(embedder, texts, titles):
    import torch

    sample = [texts[i] for i in np.random.default_rng(SEED).choice(len(texts), 16 if QUICK else 80)]
    found = {}
    for _ in range(1 if QUICK else 3):
        for threads in (1, 4):
            torch.set_num_threads(threads)
            embedder.embed(sample[:4])
            for batch in BATCHES if threads == 4 else [8]:
                start = time.perf_counter()
                embedder.embed(sample, batch_size=batch)
                took = 1e3 * (time.perf_counter() - start) / len(sample)
                found.setdefault(("chunk", threads, batch), []).append(took)
            for title in titles[:50]:
                start = time.perf_counter()
                embedder.embed([title])
                took = 1e3 * (time.perf_counter() - start)
                found.setdefault(("question", threads, 1), []).append(took)
    torch.set_num_threads(4)
    return [{"what": what, "threads": threads, "batch": batch, "ms": float(np.median(times)),
             "p95_ms": float(np.percentile(times, 95))}
            for (what, threads, batch), times in found.items()]  # fmt: skip


# --- 2. indexes ----------------------------------------------------------------------------------------


def indexes(ds):
    """Every setting is timed once per round, one after the other, so that all see the same computer."""
    warm = Dataset("warm", ds.vectors[:600], ds.queries, "cosine")  # Numba compiles here, not below
    for storage in ("float32", "int8"):
        build_index(HNSWIndex(ds.dim, "cosine", storage=storage), warm)
    build_index(PQIndex(ds.dim, "cosine", m=PQ_BYTES, train_size=256), warm)

    made = {
        "flat": FlatIndex(ds.dim, "cosine"),
        "ivf": IVFIndex(ds.dim, "cosine"),
        "hnsw": HNSWIndex(ds.dim, "cosine"),
        "hnsw, M 32": HNSWIndex(ds.dim, "cosine", m=32),
        "flat, int8": FlatIndex(ds.dim, "cosine", storage="int8"),
        "hnsw, int8": HNSWIndex(ds.dim, "cosine", storage="int8"),
    }
    made |= {f"pq, {t} for training": PQIndex(ds.dim, "cosine", m=PQ_BYTES, train_size=t)
             for t in TRAINING}  # fmt: skip
    built = {name: [] for name in made}
    for again in range(1 if QUICK else 3):
        for name, index in made.items():
            if not again or not name.startswith("pq"):  # PQ takes long, and its time is no question
                built[name].append(build_index(index, ds))
    true, _ = ground_truth(ds, 100, CACHE_DIR)
    settings = []
    for name in made:
        knob = "nprobe" if name == "ivf" else "ef_search" if name.startswith("hnsw") else None
        settings += [(name, knob, v) for v in {"nprobe": NPROBE, "ef_search": EF, None: [None]}[knob]]
    times = {setting: [] for setting in settings}
    for _ in range(ROUNDS):
        for setting in settings:
            name, knob, value = setting
            if knob:
                setattr(made[name], knob, value)
            times[setting].append(np.mean(time_queries(made[name], ds.queries, K)))
    rows = []
    for name, knob, value in settings:
        if knob:
            setattr(made[name], knob, value)
        found, _ = made[name].search_batch(ds.queries, K)
        rows.append({"index": name, "setting": f"{knob}={value}" if knob else "", "n": ds.n,
                     "recall@10": recall_at_k(found, true, K),
                     "recall@1": recall_at_k(found, true, 1),
                     "ms": float(np.median(times[name, knob, value])),
                     "build_s": float(np.median(built[name])),
                     "memory_mb": made[name].nbytes / 1e6})  # fmt: skip
    return rows


def outliers(vectors):
    """How far the range of a dimension reaches, in standard deviations. int8 divides that range
    into 255 steps, so one extreme value makes all steps of its dimension wide.

    Three of MiniLM's 384 dimensions are 0 in every vector, up to 0.0000001. They say nothing about
    a distance and are left out here."""
    vectors = vectors.astype(np.float64)
    spread = vectors.std(axis=0)
    return np.sort((np.ptp(vectors, axis=0)[spread > 1e-6]) / spread[spread > 1e-6])


# --- reporting -------------------------------------------------------------------------------------------


def report(rows, embeds):
    print("\n| text | threads | batch | ms | p95 |\n|---|---:|---:|---:|---:|")
    for r in embeds:
        print(f"| {r['what']} | {r['threads']} | {r['batch']} | {r['ms']:.1f} | {r['p95_ms']:.1f} |")
    print("\n| index | setting | recall@10 | recall@1 | ms per query | build | memory |\n"
          "|---|---|---:|---:|---:|---:|---:|")  # fmt: skip
    for r in rows:
        print(f"| {r['index']} | {r['setting'] or ''} | {r['recall@10']:.3f} | {r['recall@1']:.3f} | "
              f"{r['ms']:.3f} | {r['build_s']:.2f} s | {r['memory_mb']:.1f} MB |")  # fmt: skip
    question = pick(embeds, what="question", threads=4)[0]["ms"]
    print(f"\nFrom a question to its chunks (embedding it: {question:.2f} ms):")
    for name, setting in USUAL.items():
        ms = pick(rows, index=name, setting=setting)[0]["ms"]
        print(f"  {LABELS[name]:12} search {ms:.3f} ms, {ms / (ms + question):.0%} of {ms + question:.2f} ms")


LABELS = {"flat": "brute force", "ivf": "IVF", "hnsw": "HNSW", "hnsw, M 32": "HNSW, M = 32"}
USUAL = {"flat": None, "ivf": "nprobe=8", "hnsw": "ef_search=50"}  # the defaults
STYLE = {"flat": ("#8a8f98", "D"), "ivf": ("#f47230", "s"), "hnsw": ("#257de0", "o"),
         "hnsw, M 32": ("#0b3d7a", "^")}  # fmt: skip


def plot(rows, embeds, path, machine):
    fig, (curve, way) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    for name, (color, marker) in STYLE.items():
        found = pick(rows, index=name)
        curve.plot([r["recall@10"] for r in found], [r["ms"] for r in found],
                   **line(color, marker, LABELS[name]))  # fmt: skip
        for r in found:
            if name in ("ivf", "hnsw") and r["setting"]:
                value = r["setting"].split("=")[1]
                where = (0, 7) if name == "ivf" else (-7, -3) if int(value) > 50 else (2, -13)
                curve.annotate(value, (r["recall@10"], r["ms"]), where, textcoords="offset points",
                               ha="right" if where[0] < 0 else "center", fontsize=7.5, color=TEXT)  # fmt: skip
    curve.set_ylim(0)
    curve.set_xlim(0.78, 1.01)  # IVF with nprobe 1 and 2 is further left: see the table
    curve.set_xlabel("recall@10 (more is better)", color=TEXT)
    curve.set_ylabel("ms per query (less is better)", color=TEXT)
    curve.set_title("the search alone\n(numbers: nprobe and ef_search)", fontsize=10, color=TEXT)
    question = pick(embeds, what="question", threads=4)[0]["ms"]
    for at, (name, setting) in enumerate(USUAL.items()):
        ms = pick(rows, index=name, setting=setting)[0]["ms"]
        way.barh(at, question, color="#c9d3e0", height=0.55, edgecolor="white")
        way.barh(at, ms, left=question, color=STYLE[name][0], height=0.55, edgecolor="white")
        way.annotate(f"{question:.1f} + {ms:.2f} ms", (question + ms, at), (5, 0), va="center",
                     textcoords="offset points", fontsize=8.5, color=TEXT,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # fmt: skip
    way.set_yticks(range(len(USUAL)), [LABELS[name] for name in USUAL])
    way.invert_yaxis()
    way.margins(x=0.32)
    way.set_xlabel("ms from a question to its chunks (less is better)", color=TEXT)
    way.set_title("embedding the question (grey)\nand the search (colour)", fontsize=10, color=TEXT)
    finish(fig, [curve, way], "Searching abstracts of real papers",
           f"{rows[0]['n']:,} chunks, D = 384, cosine, k = {K}, {HELD_OUT} titles of other papers as "
           f"queries, one thread for the search, 4 for the embedding.\nMachine: {machine}", path)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / "rag_embedding.csv", results / "rag_indexes.csv"]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        start = time.perf_counter()
        print(f"Machine: {machine}")
        vectors, texts, titles = split(VectorForge.load(COLLECTION))
        embedder = Embedder.minilm(threads=4)
        ds = Dataset(f"papers-n{len(vectors)}", vectors, embedder.embed(titles), "cosine")
        embeds = embedding(embedder, texts, titles)
        print(f"embedding measured ({time.perf_counter() - start:.0f} s)")
        ranges = outliers(vectors)
        print(f"range of a dimension: {ranges[0]:.1f} to {ranges[-1]:.1f} standard deviations, "
              f"{np.median(ranges):.1f} in the middle")  # fmt: skip
        os.sched_setaffinity(0, performance_cores()[:1])
        rows = indexes(ds)
        for found, file in zip((embeds, rows), files, strict=True):
            save_csv(found, file)
        print(f"Total {time.perf_counter() - start:.0f} s")
    embeds, rows = [load_csv(file) for file in files]  # what was saved
    report(rows, embeds)
    plot(rows, embeds, plots / "rag.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, rag.png in {plots}")


if __name__ == "__main__":
    main()
