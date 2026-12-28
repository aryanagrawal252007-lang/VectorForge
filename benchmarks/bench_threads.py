"""Bench (step 23): several threads for searching and for building IVF.

Questions:
  1. How many queries per second does one batch get with 1, 2, 4 and 8 threads (n_threads)?
  2. What happens to the time of a single query while other threads search too?
  3. How much faster is building IVF, and does Amdahl's law predict it?
  4. Brute force: our threads, OpenBLAS's own threads, or both?

Cores: this processor has 4 fast and 8 slow ones, and every fast core counts as two logical CPUs.
With "own cores", t threads may use one logical CPU of each of the t fastest cores, so 8 threads
get 4 fast and 4 slow cores. With "all CPUs", the operating system places them where it wants.
Every row of the CSVs lists the CPUs that were allowed. Threads are never tied to one core each.

"Cores alone" is a compiled loop that needs no memory. It shows how much t threads on these
cores could gain at most: less than t, because the cores are not equal.

OpenBLAS gets one thread, except in question 4. It reads that number only when NumPy is imported,
so every other number needs a process of its own (--blas).

Clustered data (100 clusters), D = 128, seed 0, k = 10, 1,000 queries, default settings. The
settings take turns, 3 or 5 times, so that a processor that slows down as it gets hot slows down
all of them; the median counts. All answers are checked to be the same as with one thread.

Run from the repository root:   python benchmarks/bench_threads.py   (about 2 min)
Test the script on 2K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/threads.csv, threads_latency.csv, threads_build.csv, threads_blas.csv
and benchmarks/plots/threads.png.
"""

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Same BLAS rule as every bench: one thread, set before NumPy is imported (see EXPERIMENTS.md).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw import (
    DIM,
    QUICK,
    SEED,
    TEXT,
    K,
    dataset,
    finish,
    line,
    performance_cores,
    pick,
)
from bench_ivf_sweep import MUTED, load_csv, plain_log_axis
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR
from numba import njit

from vectorforge.evaluation import build_index, latency_stats, machine_info, save_csv
from vectorforge.indexes import kmeans as kmeans_module
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.threads import run_chunks

NS = [2_000] if QUICK else [10_000, 100_000]
THREADS = [1, 2, 4, 8]
ROUNDS, BUILD_ROUNDS, BLAS_ROUNDS = 5, 3, 3
SECONDS = 0.1 if QUICK else 0.5  # how long the threads search together in question 2
KINDS = {"flat": FlatIndex, "ivf": IVFIndex, "hnsw": HNSWIndex}
NAMES = {"flat": "brute force", "ivf": "IVF", "hnsw": "HNSW"}
ALL_CPUS = sorted(os.sched_getaffinity(0))


def cores():
    """One logical CPU per core, the fast cores first."""
    fast = performance_cores()
    try:
        first, _, last = Path("/sys/devices/cpu_atom/cpus").read_text().strip().partition("-")
        return fast + list(range(int(first), int(last or first) + 1))
    except OSError:  # no slow cores
        return fast + [cpu for cpu in ALL_CPUS if cpu not in fast]


CORES = cores()


def allow_cpus(n_threads, mode="own cores"):
    """Limit this thread, and every thread it starts from now on. Returns the CPUs as text."""
    cpus = CORES[:n_threads] if mode == "own cores" else ALL_CPUS
    os.sched_setaffinity(0, cpus)
    return " ".join(map(str, sorted(os.sched_getaffinity(0))))


def seconds(call):
    start = time.perf_counter()
    result = call()
    return time.perf_counter() - start, result


# --- 1. one batch, shared by the threads --------------------------------------------------------


@njit(nogil=True)
def _spin(n):
    x = 0.0
    for i in range(n):
        x += (i % 7) * 0.5
    return x


def cores_alone(n_threads):
    """The same total work for every number of threads, in 64 parts."""
    run_chunks(lambda start, stop: _spin(1_000_000 if QUICK else 4_000_000), 64, 1, n_threads)


def batches(n, indexes, queries):
    """Median time of one batch for every index and setting."""
    jobs = {name: lambda t, index=index: index.search_batch(queries, K, n_threads=t)
            for name, index in indexes.items()}  # fmt: skip
    if n == NS[-1]:
        jobs["cores alone"] = cores_alone
    rows = []
    for name, job in jobs.items():
        settings = [(t, mode) for mode in ("own cores", "all CPUs") for t in THREADS]
        times, cpus, expected = {s: [] for s in settings}, {}, job(1)
        for _ in range(ROUNDS):
            for t, mode in settings:
                cpus[t, mode] = allow_cpus(t, mode)
                taken, got = seconds(lambda job=job, t=t: job(t))
                times[t, mode].append(taken)
                if got is not None and any(
                    a.tobytes() != b.tobytes() for a, b in zip(got, expected, strict=True)
                ):
                    raise RuntimeError(f"{name}: {t} threads gave other results than one")
        base = np.median(times[1, "own cores"])
        for t, mode in settings:
            taken = np.array(times[t, mode])
            rows.append({"n": n, "index": name, "n_threads": t, "mode": mode, "cpus": cpus[t, mode],
                         "batch_ms": 1e3 * np.median(taken), "min_ms": 1e3 * taken.min(),
                         "max_ms": 1e3 * taken.max(),
                         "qps": len(queries) / np.median(taken) if name in NAMES else None,
                         "speedup": base / np.median(taken)})  # fmt: skip
        print(f"  {n:>7,} {name:12}" + "  ".join(
            f"{r['n_threads']}T {r['speedup']:.2f}x" for r in rows[-8:]), flush=True)  # fmt: skip
    return rows


# --- 2. single queries, from several threads at once -----------------------------------------------


def latency(n, name, index, queries, n_threads):
    """Every thread calls `search` with one query after another, for SECONDS."""
    cpus = allow_cpus(n_threads)
    start = threading.Barrier(n_threads)
    ends = []

    def client(number):
        order = np.random.default_rng(number).permutation(len(queries))
        for i in order[:20]:
            index.search(queries[i], K)
        start.wait()
        begin, taken, now = time.perf_counter(), [], 0.0
        while now < SECONDS:
            query = queries[order[len(taken) % len(order)]]
            before = time.perf_counter()
            index.search(query, K)
            after = time.perf_counter()
            taken.append(1e3 * (after - before))
            now = after - begin
        ends.append(now)
        return taken

    with ThreadPoolExecutor(n_threads) as pool:
        taken = [ms for part in pool.map(client, range(n_threads)) for ms in part]
    stats = latency_stats(taken)
    return {"n": n, "index": name, "n_threads": n_threads, "cpus": cpus, "searches": len(taken),
            "mean_ms": stats["mean_ms"], "median_ms": float(np.median(taken)),
            "p95_ms": stats["p95_ms"], "qps": len(taken) / max(ends)}  # fmt: skip


# --- 3. building IVF ---------------------------------------------------------------------------------


def timed_build(ds, n_threads):
    """Seconds for a whole IVF build and for the steps of k-means inside it."""
    spent = {"kmeans_plusplus": 0.0, "assign": 0.0, "update_centroids": 0.0}
    originals = {name: getattr(kmeans_module, name) for name in spent}

    def timed(name):
        def call(*args, **kwargs):
            taken, result = seconds(lambda: originals[name](*args, **kwargs))
            spent[name] += taken
            return result

        return call

    for name in spent:
        setattr(kmeans_module, name, timed(name))
    index = IVFIndex(DIM)
    try:
        total, _ = seconds(lambda: index.build(np.arange(ds.n), ds.vectors, n_threads=n_threads))
    finally:
        for name, original in originals.items():
            setattr(kmeans_module, name, original)
    return {"total_s": total, "seeding_s": spent["kmeans_plusplus"], "assign_s": spent["assign"],
            "update_s": spent["update_centroids"]}, index  # fmt: skip


def builds(n):
    ds, found, cpus, cells = dataset("clustered", n), {t: [] for t in THREADS}, {}, set()
    for _ in range(BUILD_ROUNDS):
        for t in THREADS:
            cpus[t] = allow_cpus(t)
            times, index = timed_build(ds, t)
            found[t].append(times)
            cells.add((index.centroids.tobytes(), index._labels.tobytes()))
    if len(cells) != 1:
        raise RuntimeError("the cells depend on the number of threads")
    rows = []
    for t in THREADS:
        typical = sorted(found[t], key=lambda r: r["total_s"])[BUILD_ROUNDS // 2]
        rows.append({"n": n, "n_threads": t, "cpus": cpus[t], **typical})
    print(f"  {n:>7,} IVF build   " + "  ".join(
        f"{r['n_threads']}T {r['total_s']:.2f} s" for r in rows), flush=True)  # fmt: skip
    return rows


def amdahl(rows, speeds):
    """Predicted build seconds at each number of threads, from the row measured with one.

    Only the assignment is split. Amdahl: the rest + assignment / threads, which takes every core
    for as fast as the first. The second prediction divides by what the cores really gave.
    """
    split = rows[0]["assign_s"]
    rest = rows[0]["total_s"] - split
    return [(rest + split / r["n_threads"], rest + split / speeds[r["n_threads"]]) for r in rows]


# --- 4. our threads against OpenBLAS's ---------------------------------------------------------------


def blas_worker(jobs):
    """In a process of its own, whose OpenBLAS has another number of threads."""
    ds = dataset("clustered", NS[-1])
    index = FlatIndex(DIM)
    build_index(index, ds)
    times = {tuple(job): [] for job in jobs}
    for _ in range(BLAS_ROUNDS):
        for (ours, chunk), taken in times.items():
            s, (ids, _) = seconds(
                lambda t=ours, c=chunk: index.search_batch(ds.queries, K, n_threads=t, chunk_size=c)
            )
            taken.append(s)
    print(json.dumps([[*job, float(np.median(t))] for job, t in times.items()]
                     + [int(ids.sum())]))  # fmt: skip


def blas_threads(ids_sum):
    """OpenBLAS alone (with the chunk size that suits it best) and both kinds together."""
    rows = []
    for t in THREADS:
        cpus = allow_cpus(t)
        jobs = [(1, 32), (1, 128), (1, 1000)] + ([(t, 32)] if t > 1 else [])
        env = dict(os.environ, OPENBLAS_NUM_THREADS=str(t))
        command = [sys.executable, __file__, "--blas", json.dumps(jobs), *sys.argv[1:]]
        out = subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout
        *found, got_sum = json.loads(out.splitlines()[-1])
        if got_sum != ids_sum:
            raise RuntimeError(f"{t} OpenBLAS threads gave other neighbours")
        rows += [{"n": NS[-1], "our_threads": ours, "blas_threads": t, "chunk": chunk, "cpus": cpus,
                  "batch_ms": 1e3 * s, "qps": len(dataset("clustered", 100).queries) / s}
                 for ours, chunk, s in found]  # fmt: skip
    return rows


# --- running, tables, plot -----------------------------------------------------------------------------


def run():
    rows, single, built = [], [], []
    for n in NS:
        ds, indexes = dataset("clustered", n), {name: kind(DIM) for name, kind in KINDS.items()}
        allow_cpus(1)
        for index in indexes.values():
            build_index(index, ds)
        rows += batches(n, indexes, ds.queries)
        single += [latency(n, name, index, ds.queries, t)
                   for name, index in indexes.items() for t in THREADS]  # fmt: skip
        built += builds(n)
        ids_sum = int(indexes["flat"].search_batch(ds.queries, K)[0].sum())
    blas = blas_threads(ids_sum)
    os.sched_setaffinity(0, ALL_CPUS)
    return rows, single, built, blas


def gains(rows):
    """{threads: speedup} of the loop that needs no memory."""
    return {r["n_threads"]: r["speedup"] for r in pick(rows, index="cores alone", mode="own cores")}


def report(rows, single, built, blas):
    head = " | ".join(f"{t} thread{'s' * (t > 1)}" for t in THREADS)
    print("\nCPUs allowed with own cores: "
          + "; ".join(f"{r['n_threads']}: {r['cpus']}" for r in pick(built, n=NS[0])))  # fmt: skip
    print(f"\nOne batch: queries per second (speedup)\n| N | index | CPUs | {head} |\n|---:|---|---|"
          + "---:|" * len(THREADS))  # fmt: skip
    for n in NS:
        for name in [*NAMES, "cores alone"]:
            for mode in ("own cores", "all CPUs"):
                mine = pick(rows, n=n, index=name, mode=mode)
                if mine:
                    print(f"| {n:,} | {NAMES.get(name, name)} | {mode} | " + " | ".join(
                        (f"{r['qps']:,.0f} " if name in NAMES else "") + f"({r['speedup']:.2f}x)"
                        for r in mine) + " |")  # fmt: skip
    print(f"\nSingle queries from several threads at once: mean ms, p95 ms, queries per second\n"
          f"| N | index | {head} |\n|---:|---|" + "---:|" * len(THREADS))  # fmt: skip
    for n in NS:
        for name, title in NAMES.items():
            print(f"| {n:,} | {title} | " + " | ".join(
                f"{r['mean_ms']:.3f}, {r['p95_ms']:.3f}, {r['qps']:,.0f}"
                for r in pick(single, n=n, index=name)) + " |")  # fmt: skip
    print("\nBuilding IVF, seconds\n| N | threads | seeding | assignment | update | rest | total | speedup | "
          "Amdahl, equal cores | with the real cores |\n|---:|---:|" + "---:|" * 8)  # fmt: skip
    for n in NS:
        mine = pick(built, n=n)
        for r, (equal, real) in zip(mine, amdahl(mine, gains(rows)), strict=True):
            rest = r["total_s"] - r["seeding_s"] - r["assign_s"] - r["update_s"]
            print(f"| {n:,} | {r['n_threads']} | {r['seeding_s']:.3f} | {r['assign_s']:.3f} | "
                  f"{r['update_s']:.3f} | {rest:.3f} | {r['total_s']:.3f} | "
                  f"{mine[0]['total_s'] / r['total_s']:.2f}x | {equal:.3f} | {real:.3f} |")  # fmt: skip
    print(f"\nBrute force, N = {NS[-1]:,}: queries per second\n| our threads | OpenBLAS threads | "
          "queries per chunk | queries/s |\n|---:|---:|---:|---:|")  # fmt: skip
    for r in blas:
        print(f"| {r['our_threads']} | {r['blas_threads']} | {r['chunk']} | {r['qps']:,.0f} |")


def plot(rows, single, built, blas, path, machine):
    n = NS[-1]
    looks = {"flat": line("#257de0", "o", "brute force"), "ivf": line("#f47230", "s", "IVF"),
             "hnsw": line("#00b894", "^", "HNSW")}  # fmt: skip
    grey = {"color": MUTED, "linewidth": 1.4}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    (speed, one), (build, versus) = axes
    for name, look in looks.items():
        mine = pick(rows, n=n, index=name, mode="own cores")
        speed.plot(THREADS, [r["speedup"] for r in mine], **look)
        mine = pick(single, n=n, index=name)
        one.plot(THREADS, [r["mean_ms"] for r in mine], **look)
    real = gains(rows)
    speed.plot(THREADS, [real[t] for t in THREADS], linestyle="--", **grey,
               label="cores alone, or Amdahl with them")  # fmt: skip
    speed.plot(THREADS, THREADS, linestyle=":", **grey, label="equal cores (Amdahl's law)")
    speed.set_title(f"one batch of {len(dataset('clustered', 100).queries):,}, N = {n:,}",
                    fontsize=10, color=TEXT)  # fmt: skip
    speed.set_ylabel("times faster than 1 thread", color=TEXT)
    speed.set_yticks([1, 2, 4, 6, 8])
    one.set(yscale="log")
    plain_log_axis(one.yaxis, lambda v: f"{v:g}")
    one.set_title(f"time of one query while all threads search, N = {n:,}", fontsize=10, color=TEXT)
    one.set_ylabel("mean ms per query (log)", color=TEXT)
    mine = pick(built, n=n)
    predicted = amdahl(mine, real)
    build.plot(THREADS, [r["total_s"] for r in mine], color=TEXT, marker="D", linewidth=1.6,
               markersize=5)  # fmt: skip
    build.plot(THREADS, [b for _, b in predicted], linestyle="--", **grey)
    build.plot(THREADS, [a for a, _ in predicted], linestyle=":", **grey)
    build.annotate("measured", (THREADS[1], mine[1]["total_s"]), (6, 6), fontsize=9, color=TEXT,
                   textcoords="offset points")  # fmt: skip
    build.set_ylim(0, 1.15 * mine[0]["total_s"])
    build.set_title(f"building IVF, N = {n:,}", fontsize=10, color=TEXT)
    build.set_ylabel("seconds", color=TEXT)
    for ax in (speed, one, build):
        ax.set_xscale("log", base=2)
        ax.set_xticks(THREADS, [str(t) for t in THREADS])
        ax.minorticks_off()
        ax.set_xlabel("threads (8 = 4 fast + 4 slow cores)", color=TEXT)
    bars = []
    for t in (4, 8):
        ours = pick(rows, n=n, index="flat", mode="own cores", n_threads=t)[0]["qps"]
        alone = max(r["qps"] for r in pick(blas, blas_threads=t, our_threads=1))
        both = pick(blas, blas_threads=t, our_threads=t)[0]["qps"]
        bars += [(f"{t} of ours", ours, "#257de0"), (f"{t} of OpenBLAS", alone, "#8fbcee"),
                 (f"both ({t} x {t})", both, "#c9c9c9")]  # fmt: skip
    places = [0, 1, 2, 3.6, 4.6, 5.6]
    versus.barh(places, [b[1] for b in bars], color=[b[2] for b in bars], height=0.8)
    for place, (_, qps, _) in zip(places, bars, strict=True):
        versus.annotate(f"{qps:,.0f}", (qps, place), (4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)  # fmt: skip
    versus.set_yticks(places, [b[0] for b in bars])
    versus.invert_yaxis()
    versus.margins(x=0.12)
    versus.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    versus.set_title(f"brute force: whose threads? N = {n:,}", fontsize=10, color=TEXT)
    versus.set_xlabel("queries per second (more is better)", color=TEXT)
    finish(fig, axes, "Searching and building with several threads (clustered data)",
           f"The y-axes differ. D = {DIM}, k = {K}, one seed ({SEED}), OpenBLAS with 1 thread except "
           f"bottom right.\nMachine: {machine}", path, columns=3)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    names = ("threads", "threads_latency", "threads_build", "threads_blas")
    files = [results / f"{name}.csv" for name in names]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        start = time.perf_counter()
        print(f"Machine: {machine}")
        for found, file in zip(run(), files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - start:.0f} s")
    tables = [load_csv(file) for file in files]  # report what was saved
    report(*tables)
    plot(*tables, plots / "threads.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, threads.png in {plots}")


if __name__ == "__main__":
    if "--blas" in sys.argv[1:]:
        blas_worker(json.loads(sys.argv[sys.argv.index("--blas") + 1]))
    else:
        main()
