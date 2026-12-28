"""Bench (step 25): vectors stored as float32 or rounded to int8, for brute force and HNSW.

Questions:
  1. How much memory does int8 save, for the vectors and for a whole index?
  2. How much faster is a query, one at a time and 32 at a time, and why not always?
  3. How much recall does the rounding cost, and does HNSW lose more than brute force?
  4. What does one extreme value do to the levels?

Data: clustered (100 clusters) and random, 10K and 100K x 128, seed 0, l2, k = 10, 1,000 queries. The
true neighbours are those of the original vectors. One thread for everything: one BLAS thread, no
n_threads, and the program may use one performance core only. float32 and int8 are always timed one
right after the other, and float32 brute force once more at the end, to see whether the computer
slowed down. A small index of each kind is built first, so that no time includes Numba's compiler.

Run from the repository root:   python benchmarks/bench_int8.py
Test the script on 2K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/int8.csv, int8_scan.csv, int8_recall.csv and benchmarks/plots/int8.png.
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
    EF_SEARCHES,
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
from bench_ivf_sweep import MUTED, load_csv, plain_log_axis, style
from bench_lsh import ask
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.evaluation import (
    GT_K,
    build_index,
    ground_truth,
    machine_info,
    recall_at_k,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex, _code_dots
from vectorforge.indexes.hnsw import HNSWIndex

NS = [1_000, 2_000] if QUICK else [10_000, 100_000]
KINDS = ["clustered", "random"]
STORAGES = ["float32", "int8"]
BATCH = 32  # queries at a time: as many as every search_batch works on together
AT_A_TIME = [1, 2, 3, 4, 6, 8, 16, 32]
REPEATS = 15
OUTLIER = 100.0  # the value of every dimension of one extra vector
COLORS = {"float32": "#257de0", "int8": "#f47230"}
MARKERS = {"float32": "o", "int8": "s"}


# --- measuring ---------------------------------------------------------------------------------


def median_ms(fn, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(1e3 * (time.perf_counter() - start))
    return float(np.median(times))


def batch_ms(index, queries):
    """ms per query when BATCH different queries are asked together."""
    whole = queries[: len(queries) // BATCH * BATCH]
    return median_ms(lambda: index.search_batch(whole, K), 5) / len(whole)


def measure(kind, n):
    """Flat and HNSW with both storages on one dataset: the rows of int8.csv."""
    ds = dataset(kind, n)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    rows, rounded = [], None
    for name, make in (("flat", FlatIndex), ("hnsw", HNSWIndex)):
        indexes = {storage: make(DIM, storage=storage) for storage in STORAGES}
        build_s = {storage: build_index(index, ds) for storage, index in indexes.items()}
        if name == "flat":  # what the rounded vectors' own nearest neighbours are
            rounded = indexes["int8"].search_batch(ds.queries, K)[0]
        for ef in [0] if name == "flat" else EF_SEARCHES:
            options = {"ef_search": ef} if ef else {}
            for storage, index in indexes.items():
                answers = ask(index, ds.queries, true, **options)
                ids = index.search_batch(ds.queries, K, **options)[0]
                store = index._store
                rows.append({
                    "data": kind, "n": n, "index": name, "storage": storage, "ef_search": ef, **answers,
                    "recall_of_rounded": recall_at_k(ids, rounded, K),
                    "batch_ms": batch_ms(index, ds.queries) if name == "flat" else None,
                    "build_s": build_s[storage], "memory_mb": index.nbytes / 1e6,
                    "vectors_mb": store.data.nbytes / 1e6,
                })  # fmt: skip
        print(f"  {kind}, {n:,}, {name}: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows


def scan_ways(n):
    """ms per query to get all dot products, by the number of queries at a time: float32, and the
    two ways to do it with codes."""
    ds, rows = dataset("clustered", n), []
    store = FlatIndex(DIM, storage="int8")
    store.build(np.arange(n), ds.vectors)
    codes, levels = store._store.data, store._store.quantizer
    for q in AT_A_TIME:
        queries = ds.queries[:q]
        rows.append({
            "n": n, "queries": q,
            "float32": median_ms(lambda queries=queries: queries @ ds.vectors.T) / q,
            "loop": median_ms(lambda queries=queries: _code_dots(queries, codes, levels, True)) / q,
            "blocks": median_ms(lambda queries=queries: _code_dots(queries, codes, levels, False)) / q,
        })  # fmt: skip
    return rows


def recall_cases(n):
    """Brute force on codes: the recall per dataset and metric, and with one extreme vector."""
    rows = []
    for kind in KINDS:
        ds = dataset(kind, n)
        cases = [(metric, None) for metric in ("l2", "cosine", "dot")]
        for metric, outlier in [*cases, ("l2", OUTLIER)] if kind == "clustered" else cases:
            exact, index = FlatIndex(DIM, metric), FlatIndex(DIM, metric, storage="int8")
            exact.build(np.arange(n), ds.vectors)
            vectors, ids = ds.vectors, np.arange(n)
            if outlier is not None:
                vectors = np.vstack([vectors, np.full((1, DIM), outlier, dtype=np.float32)])
                ids = np.arange(n + 1)
            index.build(ids, vectors)
            true = exact.search_batch(ds.queries, K)[0]
            found = index.search_batch(ds.queries, 5 * K)[0]
            levels = index._store.quantizer
            row = {"data": kind, "n": n, "metric": metric, "outlier": outlier or 0.0,
                   "recall": recall_at_k(found[:, :K], true, K), "step": float(levels.step.mean())}  # fmt: skip
            for deep in (2 * K, 5 * K):  # how many of the true ones are among more results
                hits = [np.isin(t, f[:deep]).mean() for t, f in zip(true, found, strict=True)]
                row[f"in_top_{deep}"] = float(np.mean(hits))
            if outlier is None and metric == "l2":
                errors = (index._store.vectors - ds.vectors) / levels.step
                row |= {"largest_error": float(np.abs(errors).max()),
                        "rms_error": float(np.sqrt((errors**2).mean()))}  # fmt: skip
            rows.append({"largest_error": None, "rms_error": None} | row)
    return rows


def run():
    os.sched_setaffinity(0, performance_cores()[:1])
    ds = dataset("clustered", 1_000)
    for storage in STORAGES:  # compile everything
        index = HNSWIndex(DIM, storage=storage)
        index.build(np.arange(1_000), ds.vectors)
        index.search_batch(ds.queries, K)
    rows = [r for kind in KINDS for n in NS for r in measure(kind, n)]
    ways = [r for n in NS for r in scan_ways(n)]
    recalls = recall_cases(NS[-1])
    ds = dataset("clustered", NS[-1])
    flat = FlatIndex(DIM)
    flat.build(np.arange(ds.n), ds.vectors)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    again = {"index": "flat again", "batch_ms": batch_ms(flat, ds.queries), **ask(flat, ds.queries, true)}
    first = pick(rows, data="clustered", n=ds.n, index="flat", storage="float32")[0]
    return [*rows, first | again], ways, recalls


# --- reporting ---------------------------------------------------------------------------------


def report(rows, ways, recalls):
    def both(kind, n, index, ef=0):
        return [pick(rows, data=kind, n=n, index=index, storage=s, ef_search=ef)[0] for s in STORAGES]

    print("\nBrute force, float32 / int8\n| data | N | recall@10 | ms, one at a time | faster | ms, "
          f"{BATCH} at a time | faster | memory MB | build s |\n|---|---:|" + "---:|" * 7)  # fmt: skip
    for kind in KINDS:
        for n in NS:
            a, b = both(kind, n, "flat")
            print(f"| {kind} | {n:,} | {a['recall']:.3f} / {b['recall']:.3f} | {a['mean_ms']:.3f} / "
                  f"{b['mean_ms']:.3f} | {a['mean_ms'] / b['mean_ms']:.1f}x | {a['batch_ms']:.3f} / "
                  f"{b['batch_ms']:.3f} | {a['batch_ms'] / b['batch_ms']:.1f}x | {a['memory_mb']:.1f} / "
                  f"{b['memory_mb']:.1f} | {a['build_s']:.2f} / {b['build_s']:.2f} |")  # fmt: skip
    a, b = both("clustered", NS[-1], "flat")[0], pick(rows, index="flat again")[0]
    print(f"\nfloat32 brute force at the start / end: {a['mean_ms']:.3f} / {b['mean_ms']:.3f} ms one at a "
          f"time, {a['batch_ms']:.3f} / {b['batch_ms']:.3f} ms {BATCH} at a time")  # fmt: skip
    for kind in KINDS:
        for n in NS:
            print(f"\nHNSW, {kind}, {n:,}: float32 / int8\n| ef_search | recall@10 | ms | int8 takes | int8 "
                  "against int8 brute force |\n|---:|" + "---:|" * 4)  # fmt: skip
            for ef in EF_SEARCHES:
                a, b = both(kind, n, "hnsw", ef)
                print(f"| {ef} | {a['recall']:.3f} / {b['recall']:.3f} | {a['mean_ms']:.3f} / {b['mean_ms']:.3f} "
                      f"| {b['mean_ms'] / a['mean_ms'] - 1:+.0%} | {b['recall_of_rounded']:.3f} |")  # fmt: skip
            print(f"memory {a['memory_mb']:.1f} / {b['memory_mb']:.1f} MB, build {a['build_s']:.2f} / "
                  f"{b['build_s']:.2f} s")  # fmt: skip
    print("\nAll dot products, ms per query\n| N | queries at a time | float32 | int8, loop | int8, blocks |\n"
          "|---:|---:|---:|---:|---:|")  # fmt: skip
    for r in ways:
        print(f"| {r['n']:,} | {r['queries']} | {r['float32']:.3f} | {r['loop']:.3f} | {r['blocks']:.3f} |")
    print(f"\nBrute force on codes at {NS[-1]:,}\n| data | metric | one vector of | mean step | recall@10 | true 10 "
          "in top 20 | in top 50 | largest error, steps | rms error, steps |\n|---|---|" + "---:|" * 7)  # fmt: skip
    for r in recalls:
        errors = " | ".join("" if r[key] is None else f"{r[key]:.4f}" for key in ("largest_error", "rms_error"))
        print(f"| {r['data']} | {r['metric']} | {r['outlier'] or ''} | {r['step']:.4f} | {r['recall']:.4f} | "
              f"{r['in_top_20']:.4f} | {r['in_top_50']:.4f} | {errors} |")  # fmt: skip


def plot(rows, ways, path, machine):
    n = NS[-1]
    fig, ((memory, scan), below) = plt.subplots(2, 2, figsize=(12.5, 9.5))
    bars = [(index, storage) for index in ("flat", "hnsw") for storage in STORAGES]
    names = {"flat": "Flat", "hnsw": "HNSW"}
    for y, (index, storage) in enumerate(bars):
        r = pick(rows, data="clustered", n=n, index=index, storage=storage)[0]
        rest = r["memory_mb"] - r["vectors_mb"]
        memory.barh(y, r["vectors_mb"], 0.62, color=COLORS[storage], edgecolor="white", linewidth=2)
        memory.barh(y, rest, 0.62, left=r["vectors_mb"], color=COLORS[storage], alpha=0.35,
                    edgecolor="white", linewidth=2)  # fmt: skip
        memory.text(r["memory_mb"], y, f"  {r['memory_mb']:.1f} MB", va="center", fontsize=9, color=TEXT)
    memory.set_yticks(range(len(bars)), [f"{names[i]}, {s}" for i, s in bars])
    memory.invert_yaxis()
    memory.set_xlim(0, 1.17 * max(r["memory_mb"] for r in pick(rows, n=n)))
    memory.set_xlabel("MB: the vectors (dark), ids, lengths and links (light)", color=TEXT)
    memory.set_title(f"memory for {n:,} vectors", fontsize=10, color=TEXT)
    looks = {
        "float32": line(COLORS["float32"], "o", "float32, matrix multiply"),
        "loop": line(COLORS["int8"], "s", "int8, compiled loop over the codes"),
        "blocks": line("#a0420f", "D", "int8, decoded in blocks, matrix multiply") | {"linestyle": "--"},
    }
    for way, look in looks.items():
        scan.plot(AT_A_TIME, [r[way] for r in pick(ways, n=n)], **look)
    scan.set(xscale="log", ylim=(0, None))
    ticks_at(scan.xaxis, AT_A_TIME)
    scan.set_xlabel("queries at a time (log)", color=TEXT)
    scan.set_ylabel("ms per query", color=TEXT)
    scan.set_title(f"brute force: all dot products with {n:,} vectors", fontsize=10, color=TEXT)
    for ax, kind in zip(below, KINDS, strict=True):
        for storage in STORAGES:
            mine = pick(rows, data=kind, n=n, index="hnsw", storage=storage)
            ax.plot([r["mean_ms"] for r in mine], [r["recall"] for r in mine],
                    **line(COLORS[storage], MARKERS[storage], f"HNSW, {storage}"))  # fmt: skip
        limit = pick(rows, data=kind, n=n, index="flat", storage="int8")[0]["recall"]
        ax.axhline(limit, color=MUTED, linestyle=":", linewidth=1.2, label="brute force, int8")
        ax.set(xscale="log")
        plain_log_axis(ax.xaxis, lambda v: f"{v:g}")
        ax.set_xlabel("ms per query, one at a time (log)", color=TEXT)
        ax.set_ylabel("recall@10", color=TEXT)
        ax.set_title(f"{kind} data, {n:,} vectors: ef_search from {EF_SEARCHES[0]} to {EF_SEARCHES[-1]}",
                     fontsize=10, color=TEXT)  # fmt: skip
    for ax in (memory, scan, *below):
        style(ax)
        if ax is not memory:
            ax.legend(fontsize=8.5, frameon=True, framealpha=0.9, edgecolor="none", labelcolor=TEXT)
    memory.grid(axis="y", visible=False)
    fig.suptitle("Vectors stored as float32 or int8: memory, time and recall", color=TEXT)
    fig.text(0.5, 0.005, f"D = {DIM}, l2, k = {K}, {N_QUERIES:,} queries, one seed ({SEED}), 1 thread. The axes of the two "
             f"lower plots differ.\nMachine: {machine}", ha="center", fontsize=8, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / f"{name}.csv" for name in ("int8", "int8_scan", "int8_recall")]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        for found, file in zip(run(), files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - START:.0f} s")
    rows, ways, recalls = (load_csv(file) for file in files)  # report what was saved
    report(rows, ways, recalls)
    plot(rows, ways, plots / "int8.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, and int8.png in {plots}")


START = time.perf_counter()
if __name__ == "__main__":
    main()
