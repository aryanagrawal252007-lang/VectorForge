"""Bench (step 26): Product Quantization, m bytes per vector, against Flat with float32 and int8.

Questions:
  1. How do recall, time, memory and build time depend on m, the number of pieces of a vector?
  2. How many of the true neighbours are among the best 100, 500 or 1,000, where a re-ranking could
     still find them? And how many would be there by picking the same number at random from the
     query's own cluster?
  3. How many training vectors do the centroids need?
  4. How well do the estimated distances agree with the true ones: over all vectors, and among the
     1,000 nearest?
  5. Where does the memory go: codes, codebooks, ids, and vectors kept as they are?

Data: clustered (100 clusters) and random, 100K x 128, seed 0, l2, k = 10, 1,000 queries. One thread
for everything: one BLAS thread, no n_threads, and the program may use one performance core only.
Brute force on float32 is timed before and after, to see whether the computer slowed down.

Run from the repository root:   python benchmarks/bench_pq.py
Test the script on 4K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/pq.csv, pq_training.csv and benchmarks/plots/pq.png.
"""

import os
import sys
import time

# Same BLAS rule as every bench: one thread, set before NumPy is imported (see EXPERIMENTS.md).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw import (
    DIM,
    N_QUERIES,
    QUICK,
    SEED,
    TEXT,
    K,
    dataset,
    line,
    performance_cores,
    pick,
    ticks_at,
)
from bench_int8 import BATCH, batch_ms
from bench_ivf_sweep import MUTED, load_csv, plain_log_axis, style
from bench_lsh import ask
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.evaluation import (
    GT_K,
    build_index,
    ground_truth,
    machine_info,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.kmeans import assign
from vectorforge.indexes.pq import PQIndex
from vectorforge.metrics import distance

N = 4_000 if QUICK else 100_000
KINDS = ["clustered", "random"]
MS = [4, 8, 16, 32]
TRAIN_SIZES = [256, 1_024, 4_000] if QUICK else [256, 1_024, 2_560, 10_240, 25_600]
TRAIN_M = 16
DEPTHS = [10, 100, 500, 1_000]  # the best so many are looked through for the true top 10
NEAR = 1_000
CORRELATION_QUERIES = 50
COLORS = {"clustered": "#257de0", "random": "#f47230"}
MARKERS = {"clustered": "o", "random": "s"}
DEPTH_COLORS = {10: "#84b9f3", 100: "#4a97e8", 500: "#1f66bd", 1_000: "#0b3266"}
DEPTH_MARKERS = {10: "o", 100: "s", 500: "^", 1_000: "D"}


# --- measuring ---------------------------------------------------------------------------------


def quality(index, ds, true):
    """How many of the true top 10 are among the best 10 to 1,000; and the two correlations."""
    found = index.search_batch(ds.queries, max(DEPTHS))[0]
    row = {f"in_top_{depth}": float(np.mean([
        np.isin(t, f[:depth]).mean() for t, f in zip(true, found, strict=True)
    ])) for depth in DEPTHS}  # fmt: skip
    queries = ds.queries[:CORRELATION_QUERIES]
    exact = distance(queries, ds.vectors, "l2")
    guess = distance(queries, index._store.vectors, "l2")
    near = np.argpartition(exact, NEAR, axis=1)[:, :NEAR]
    inside = [np.corrcoef(e[i], g[i])[0, 1] for e, g, i in zip(exact, guess, near, strict=True)]
    return row | {"correlation": float(np.corrcoef(exact.ravel(), guess.ravel())[0, 1]),
                  "correlation_near": float(np.mean(inside))}  # fmt: skip


def memory_parts(index):
    """Where the bytes are. ids: with their lengths and the id -> row dict."""
    store = index._store
    data, meaning = store.data.nbytes, 0 if store.quantizer is None else store.quantizer.nbytes
    kept = store.storage == "float32"
    return {"memory_mb": index.nbytes / 1e6, "originals_mb": data / 1e6 if kept else 0.0,
            "codes_mb": 0.0 if kept else data / 1e6, "codebooks_mb": meaning / 1e6,
            "ids_mb": (index.nbytes - data - meaning) / 1e6}  # fmt: skip


def by_chance(kind, ds, true):
    """The share of the true top 10 that is found by picking vectors at random from the query's own
    cluster, for every depth. Random data has no clusters, so there the picks are from everywhere.

    No need to roll dice: if t of the 10 are in a cluster of c vectors, then picking p of them finds
    t x p / c on average. A pick larger than the cluster takes all of it, and nothing else.
    """
    if kind == "random":
        return {depth: min(1.0, depth / ds.n) for depth in DEPTHS}
    # make_clustered draws its centres first, so the same seed gives them again.
    centres = np.random.default_rng(SEED).standard_normal((100, DIM), dtype=np.float32)
    own, gaps = assign(ds.queries, centres)
    assert gaps.max() < DIM / 2, "these are not the centres of the data"  # expected: DIM / 4
    cluster = assign(ds.vectors, centres)[0]
    inside = (cluster[true] == own[:, None]).mean(axis=1)
    sizes = np.bincount(cluster, minlength=100)[own]
    return {depth: float((inside * np.minimum(1, depth / sizes)).mean()) for depth in DEPTHS}


def measure(kind):
    ds = dataset(kind, N)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    chance, rows = by_chance(kind, ds, true), []

    def add(name, index, m, build_s, quality_of=None):
        if build_s is None:
            build_s = build_index(index, ds)
        empty = dict.fromkeys([f"in_top_{d}" for d in DEPTHS] + ["correlation", "correlation_near"])
        rows.append({
            "data": kind, "n": N, "index": name, "m": m, **ask(index, ds.queries, true),
            "batch_ms": batch_ms(index, ds.queries), "build_s": build_s, **memory_parts(index),
            **{f"chance_{depth}": share for depth, share in chance.items()},
            **(quality_of(index, ds, true) if quality_of else empty),
        })  # fmt: skip

    flat = FlatIndex(DIM)
    add("float32", flat, 0, None)
    add("int8", FlatIndex(DIM, storage="int8"), 0, None, quality)
    for m in MS:
        add("pq", PQIndex(DIM, m=m), m, None, quality)
    add("float32 again", flat, 0, rows[0]["build_s"])
    print(f"  {kind}: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows


def training(kind):
    """Quality and build time by the number of training vectors, always with TRAIN_M pieces."""
    ds, rows = dataset(kind, N), []
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    for size in TRAIN_SIZES:
        index = PQIndex(DIM, m=TRAIN_M, train_size=size)
        build_s = build_index(index, ds)
        rows.append({"data": kind, "n": N, "m": TRAIN_M, "train_size": size, "build_s": build_s,
                     **quality(index, ds, true)})  # fmt: skip
    print(f"  {kind}, training sizes: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows


def run():
    os.sched_setaffinity(0, performance_cores()[:1])
    small = dataset("clustered", 1_000)
    for index in (PQIndex(DIM), FlatIndex(DIM, storage="int8")):  # compile everything
        index.build(np.arange(1_000), small.vectors)
        index.search_batch(small.queries[:BATCH], K)
        index.search(small.queries[0], K)
    return [r for kind in KINDS for r in measure(kind)], [r for kind in KINDS for r in training(kind)]


# --- reporting ---------------------------------------------------------------------------------


def report(rows, sizes):
    for kind in KINDS:
        base = pick(rows, data=kind, index="float32")[0]
        print(f"\n{kind}, {N:,} vectors\n| index | recall@10 | in best 100 | in best 500 | in best 1,000 | correlation "
              "| among the 1,000 nearest | ms, one at a time | faster than float32 | "
              f"ms, {BATCH} at a time | build s |\n|---|" + "---:|" * 10)  # fmt: skip
        for r in pick(rows, data=kind):
            quality_cells = [r["in_top_100"], r["in_top_500"], r["in_top_1000"], r["correlation"], r["correlation_near"]]
            cells = " | ".join("" if v is None else f"{v:.3f}" for v in quality_cells)
            name = f"PQ, m = {r['m']}" if r["index"] == "pq" else r["index"]
            print(f"| {name} | {r['recall']:.3f} | {cells} | {r['mean_ms']:.3f} | "
                  f"{base['mean_ms'] / r['mean_ms']:.1f}x | {r['batch_ms']:.3f} | {r['build_s']:.2f} |")  # fmt: skip
        where = "the own cluster" if kind == "clustered" else "everywhere"
        print(f"| picked at random from {where} | " + " | ".join(f"{base[f'chance_{d}']:.3f}" for d in DEPTHS)
              + " |" * 7)  # fmt: skip
    print("\nMemory in MB, clustered\n| index | whole | codes | codebooks | ids, lengths, dict | original vectors |\n"
          "|---|" + "---:|" * 5)  # fmt: skip
    for r in pick(rows, data="clustered"):
        if r["index"] != "float32 again":
            name = f"PQ, m = {r['m']}" if r["index"] == "pq" else r["index"]
            print(f"| {name} | " + " | ".join(f"{r[key]:.2f}" for key in (
                "memory_mb", "codes_mb", "codebooks_mb", "ids_mb", "originals_mb")) + " |")  # fmt: skip
    print(f"\nTraining vectors, m = {TRAIN_M}\n| data | training vectors | recall@10 | in top 100 | in top 500 | "
          "correlation | build s |\n|---|" + "---:|" * 6)  # fmt: skip
    for r in sizes:
        print(f"| {r['data']} | {r['train_size']:,} | {r['in_top_10']:.3f} | {r['in_top_100']:.3f} | "
              f"{r['in_top_500']:.3f} | {r['correlation']:.3f} | {r['build_s']:.2f} |")  # fmt: skip


def plot(rows, sizes, path, machine):
    fig, ((clustered, random), (speed, train)) = plt.subplots(2, 2, figsize=(12.5, 9.5))
    for ax, kind in ((clustered, "clustered"), (random, "random")):
        mine = pick(rows, data=kind, index="pq")
        for depth in reversed(DEPTHS):
            label = "recall@10" if depth == K else f"true top 10 among the best {depth:,}"
            ax.axhline(mine[0][f"chance_{depth}"], color=DEPTH_COLORS[depth], linestyle=":", linewidth=1.4)
            ax.plot(MS, [r[f"in_top_{depth}"] for r in mine],
                    **line(DEPTH_COLORS[depth], DEPTH_MARKERS[depth], label))  # fmt: skip
        where = "from the query's own cluster" if kind == "clustered" else "from all vectors"
        ax.set_title(f"{kind} data (dotted: as many picked at random {where})", fontsize=10, color=TEXT)
        ax.set_xlabel("bytes per vector, m (log)", color=TEXT)
        ax.set_ylabel("share found", color=TEXT)
        ax.set(xscale="log")
        ticks_at(ax.xaxis, MS)
    mine = pick(rows, data="clustered", index="pq")
    speed.plot(MS, [r["mean_ms"] for r in mine], **line("#00b894", "^", "PQ, one query at a time"))
    speed.plot(MS, [r["batch_ms"] for r in mine],
               **line("#00b894", "v", f"PQ, {BATCH} at a time") | {"linestyle": "--"})  # fmt: skip
    for name, color in (("float32", COLORS["clustered"]), ("int8", COLORS["random"])):
        r = pick(rows, data="clustered", index=name)[0]
        speed.axhline(r["mean_ms"], color=color, linewidth=1.4, label=f"{name}, one at a time")
        speed.axhline(r["batch_ms"], color=color, linewidth=1.4, linestyle="--", label=f"{name}, {BATCH} at a time")
    speed.set(xscale="log", yscale="log")
    ticks_at(speed.xaxis, MS)
    low, high = speed.get_ylim()
    speed.set_ylim(low, high * (high / low) ** 0.45)  # room for the legend above the lines
    plain_log_axis(speed.yaxis, lambda v: f"{v:g}")
    speed.set_xlabel("bytes per vector, m (log)", color=TEXT)
    speed.set_ylabel("ms per query (log)", color=TEXT)
    speed.set_title("time, clustered data (the lines without markers do not depend on m)", fontsize=10, color=TEXT)
    for kind in KINDS:
        some = pick(sizes, data=kind)
        for depth, dashes in ((500, "-"), (10, "--")):
            label = f"{kind}, " + ("recall@10" if depth == K else f"among the best {depth}")
            train.plot(TRAIN_SIZES, [r[f"in_top_{depth}"] for r in some],
                       **line(COLORS[kind], MARKERS[kind], label) | {"linestyle": dashes})  # fmt: skip
    train.set(xscale="log")
    ticks_at(train.xaxis, TRAIN_SIZES)
    train.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    train.set_xlabel("training vectors (log)", color=TEXT)
    train.set_ylabel("share found", color=TEXT)
    train.set_title(f"how many vectors the centroids need, m = {TRAIN_M}", fontsize=10, color=TEXT)
    for ax in (clustered, random, speed, train):
        style(ax)
        if ax is not speed:  # shares end at 1; above that is room for the legend
            ax.set(ylim=(-0.03, 1.3), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1])
        ax.legend(fontsize=8, ncols=2, loc="upper center", frameon=False, labelcolor=TEXT)
    fig.suptitle("Product Quantization: m bytes per vector, without re-ranking", color=TEXT)
    fig.text(0.5, 0.005, f"N = {N:,}, D = {DIM}, l2, k = {K}, {N_QUERIES:,} queries, one seed ({SEED}), 1 thread.\n"
             f"Machine: {machine}", ha="center", fontsize=8, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / f"{name}.csv" for name in ("pq", "pq_training")]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        for found, file in zip(run(), files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - START:.0f} s")
    rows, sizes = (load_csv(file) for file in files)  # report what was saved
    report(rows, sizes)
    plot(rows, sizes, plots / "pq.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, and pq.png in {plots}")


START = time.perf_counter()
if __name__ == "__main__":
    main()
