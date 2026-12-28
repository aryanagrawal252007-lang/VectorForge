"""Bench (step 20): saving and loading every index, with the files read into memory or mapped.

Questions:
  1. How long do saving and loading take, and how big are the files, against building again?
  2. What do the first queries cost after each kind of load, with cold and with warm files?
  3. What does the first `add` after a load cost, in time and in memory?

Cold: the files are not in memory (the system was told to forget them), so they come from the
disk. Warm: they are in the system's page cache, as they are right after a save or an earlier load.
The bytes read from the disk are recorded too, which shows whether "cold" and "warm" were true.

Clustered data, D = 128, seed 0, k = 10, default settings of each index, HNSW compiled.
For each index and N (1K, 10K, 100K):
  build and save   built once; saved REPEATS times over the same folder, as a program would
  load             REPEATS times for each of cold/warm x memory/mapped, taking turns: load, then
                   100 different queries one at a time. Every answer is compared with the original's.
At the largest N, in a new process for each: importing Numba, load, first query, first two adds.

Run from the repository root:   python benchmarks/bench_persistence.py   (about 1 min)
Test the script on 1K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
The indexes are saved in .cache/, which must be on a real disk: /tmp is often kept in memory.
Writes benchmarks/results/persistence.csv, persistence_curves.csv (time after each query),
persistence_new_process.csv, and benchmarks/plots/persistence.png.
"""

import multiprocessing
import os
import shutil
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
)
from bench_ivf_sweep import load_csv
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.engine import INDEXES
from vectorforge.evaluation import build_index, machine_info, save_csv

NS = [1_000] if QUICK else [1_000, 10_000, 100_000]
REPEATS = 7  # medians of 7: a disk is noisier than a CPU
N_FIRST = 100  # queries after each load
FILES, MODES = ("cold", "warm"), ("memory", "mapped")
FOLDER = CACHE_DIR.parent / "persistence"
NAMES = {"flat": "brute force", "ivf": "IVF", "hnsw": "HNSW"}


# --- the state of the machine ----------------------------------------------------------------


def prepare(folder, state):
    """Make a saved index's files cold or warm."""
    for file in folder.iterdir():
        if state == "warm":
            file.read_bytes()
            continue
        fd = os.open(file, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # forget this file's pages
        os.close(fd)


def from_disk():
    """MB this process has made the system read from the disk so far."""
    fields = dict(row.split(": ") for row in Path("/proc/self/io").read_text().splitlines())
    return int(fields["read_bytes"]) / 1e6


def memory_mb():
    """MB of this process's own memory: mapped files are not in it, private copies are."""
    fields = dict(row.split(":", 1) for row in Path("/proc/self/status").read_text().splitlines())
    return int(fields["RssAnon"].split()[0]) * 1024 / 1e6


# --- measuring ---------------------------------------------------------------------------------


def timed(call, *args):
    start = time.perf_counter()
    result = call(*args)
    return 1e3 * (time.perf_counter() - start), result


def save_times(index, folder):
    """Median (total, waiting for the disk to confirm) in ms, of saves over the same folder."""
    real, waited, runs = os.fsync, [0.0], []

    def fsync(fd):
        waited[0] += timed(real, fd)[0]

    os.fsync = fsync
    try:
        for _ in range(REPEATS):
            waited[0] = 0.0
            runs.append((timed(index.save, folder)[0], waited[0]))
    finally:
        os.fsync = real
    return tuple(statistics.median(column) for column in zip(*runs, strict=True))


def load_and_search(cls, folder, mode, queries):
    """(ms since the load began: after it and after each query, MB from disk: load, all; answers)"""
    disk, start = from_disk(), time.perf_counter()
    index = cls.load(folder, mmap=mode == "mapped")
    clock = [time.perf_counter() - start]
    disk_load, paused = from_disk() - disk, time.perf_counter() - start - clock[0]
    answers = []
    for query in queries:
        answers.append(index.search(query, K))
        clock.append(time.perf_counter() - start - paused)
    return [1e3 * t for t in clock], disk_load, from_disk() - disk, answers


def same(answers, expected):
    return all(np.array_equal(a, b) for x, y in zip(answers, expected, strict=True)
               for a, b in zip(x, y, strict=True))  # fmt: skip


def bench_index(name, n):
    cls, ds, folder = INDEXES[name], dataset("clustered", n), FOLDER / f"{name}_{n}"
    index = cls(DIM)
    build_ms = 1e3 * build_index(index, ds)
    save_ms, sync_ms = save_times(index, folder)
    queries = ds.queries[:N_FIRST]
    expected = [index.search(query, K) for query in queries]
    runs = {(state, mode): [] for state in FILES for mode in MODES}
    for _ in range(REPEATS):
        for (state, mode), found in runs.items():  # taking turns: no state gets the best moments
            prepare(folder, state)
            clock, disk_load, disk_all, answers = load_and_search(cls, folder, mode, queries)
            if not same(answers, expected):
                raise RuntimeError(f"{name}, {n}, {mode}: the loaded index answers differently")
            found.append((clock, disk_load, disk_all))
    rows, curves = [], []
    for (state, mode), found in runs.items():
        clocks = np.array([clock for clock, _, _ in found])
        each = np.diff(clocks, axis=1)  # the time of every single query
        rows.append({
            "index": name, "n": n, "files": state, "mode": mode,
            "build_ms": build_ms, "save_ms": save_ms, "sync_ms": sync_ms,
            "files_mb": sum(f.stat().st_size for f in folder.iterdir()) / 1e6,
            "memory_mb": index.nbytes / 1e6,
            "load_ms": np.median(clocks[:, 0]), "load_max_ms": clocks[:, 0].max(),
            "query1_ms": np.median(each[:, 0]), "query2_ms": np.median(each[:, 1]),
            "query100_ms": np.median(each[:, -10:]),
            "load_and_1_ms": np.median(clocks[:, 1]), "load_and_100_ms": np.median(clocks[:, -1]),
            "disk_load_mb": statistics.median(d for _, d, _ in found),
            "disk_all_mb": statistics.median(d for _, _, d in found),
        })  # fmt: skip
        middle = np.median(clocks, axis=0)
        curves += [{"index": name, "n": n, "files": state, "mode": mode, "queries": q, "ms": ms}
                   for q, ms in enumerate(middle)]  # fmt: skip
        print(f"  {name:4} {n:>7,} {state} {mode:6}: load {rows[-1]['load_ms']:7.2f} ms, first "
              f"query {rows[-1]['query1_ms']:6.2f}, load + 100 {rows[-1]['load_and_100_ms']:6.1f}, "
              f"from disk {rows[-1]['disk_load_mb']:.1f} + "
              f"{rows[-1]['disk_all_mb'] - rows[-1]['disk_load_mb']:.1f} MB", flush=True)
    return rows, curves


def new_process(job):
    """What a program that has just started pays, then the first two adds. Warm files."""
    name, n, mode, vectors = job
    cls, folder = INDEXES[name], FOLDER / f"{name}_{n}"
    prepare(folder, "warm")
    import_ms = 0.0
    if name == "hnsw":
        import_ms, _ = timed(__import__, "vectorforge.indexes.hnsw_fast")
    before = memory_mb()
    load_ms, index = timed(lambda: cls.load(folder, mmap=mode == "mapped"))
    query_ms, _ = timed(index.search, vectors[0], K)
    loaded = memory_mb()
    # Compiled code is fetched from Numba's cache at the first call: not part of an add's cost.
    small = cls(DIM)
    small.build(np.arange(40), vectors[:40])
    small.add([40], vectors[40:41])
    ready = memory_mb()
    add1_ms, _ = timed(index.add, [n], vectors[1:2])
    added = memory_mb()
    add2_ms, _ = timed(index.add, [n + 1], vectors[2:3])
    return {"index": name, "n": n, "mode": mode, "import_ms": import_ms, "load_ms": load_ms,
            "query1_ms": query_ms, "loaded_mb": loaded - before, "add1_ms": add1_ms,
            "add2_ms": add2_ms, "add1_mb": added - ready}  # fmt: skip


def run():
    os.sched_setaffinity(0, {performance_cores()[0]})  # one fast core, for child processes too
    warm_up = INDEXES["hnsw"](DIM)  # so that no measurement includes the compiler
    warm_up.build(np.arange(50), dataset("clustered", NS[0]).vectors[:50])
    warm_up.search(np.zeros(DIM), K)
    rows, curves = [], []
    for n in NS:
        for name in INDEXES:
            new_rows, new_curves = bench_index(name, n)
            rows += new_rows
            curves += new_curves
    some = dataset("clustered", NS[-1]).queries[:50]
    jobs = [(name, NS[-1], mode, some) for _ in range(3) for name in INDEXES for mode in MODES]
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=spawn, max_tasks_per_child=1) as pool:
        found = list(pool.map(new_process, jobs))
    fresh = []
    for i in range(len(INDEXES) * len(MODES)):  # medians of three processes
        three = found[i :: len(INDEXES) * len(MODES)]
        fresh.append({key: value if isinstance(value, str) else
                      statistics.median(r[key] for r in three)
                      for key, value in three[0].items()})  # fmt: skip
    return rows, curves, fresh


# --- tables and plot ----------------------------------------------------------------------------


def get(rows, **where):
    (row,) = [r for r in rows if all(r[key] == value for key, value in where.items())]
    return row


def report(rows, fresh):
    print("\n| index | N | build, ms | save, ms | of it, waiting for the disk | files, MB | memory, MB"
          " | load into memory, cold | warm | load mapped, cold | warm | build / cold load |")
    print("|---|" + "---:|" * 11)
    for name in INDEXES:
        for n in NS:
            cells = {(s, m): get(rows, index=name, n=n, files=s, mode=m) for m in MODES for s in FILES}
            r = cells["cold", "memory"]
            loads = " | ".join(f"{c['load_ms']:.2f}" for c in cells.values())
            print(f"| {NAMES[name]} | {n:,} | {r['build_ms']:,.1f} | {r['save_ms']:.1f} | "
                  f"{r['sync_ms']:.1f} | {r['files_mb']:.2f} | {r['memory_mb']:.2f} | {loads} | "
                  f"{r['build_ms'] / r['load_ms']:,.1f}x |")  # fmt: skip
    print(f"\nN = {NS[-1]:,}\n| index | files | loaded | load, ms | query 1 | query 2 | query ~100 | "
          "load + 1 query | load + 100 | MB from disk: load | queries |")
    print("|---|---|---|" + "---:|" * 8)
    for name in INDEXES:
        for state in FILES:
            for mode in MODES:
                r = get(rows, index=name, n=NS[-1], files=state, mode=mode)
                print(f"| {NAMES[name]} | {state} | {mode} | {r['load_ms']:.1f} | "
                      f"{r['query1_ms']:.2f} | {r['query2_ms']:.2f} | {r['query100_ms']:.3f} | "
                      f"{r['load_and_1_ms']:.1f} | {r['load_and_100_ms']:.1f} | "
                      f"{r['disk_load_mb']:.1f} | {r['disk_all_mb'] - r['disk_load_mb']:.1f} |")
    print("\nIn a new process, warm files\n| index | loaded | import Numba, ms | load | query 1 | "
          "MB after them | first add, ms | MB it added | second add, ms |")
    print("|---|---|" + "---:|" * 7)
    for r in fresh:
        print(f"| {NAMES[r['index']]} | {r['mode']} | {r['import_ms']:.0f} | {r['load_ms']:.1f} | "
              f"{r['query1_ms']:.1f} | {r['loaded_mb']:.1f} | {r['add1_ms']:.1f} | "
              f"{r['add1_mb']:.1f} | {r['add2_ms']:.2f} |")


def plot(rows, curves, path, machine):
    """Time since the load began, after each of the first queries, at the largest N."""
    fig, axes = plt.subplots(2, len(INDEXES), figsize=(12, 7.6), sharex=True, sharey="row")
    looks = {"memory": ("#257de0", "o", "read into memory"), "mapped": ("#f47230", "s", "mapped")}
    for row_axes, state in zip(axes, FILES, strict=True):
        for ax, name in zip(row_axes, INDEXES, strict=True):
            for mode, look in looks.items():
                mine = [c for c in curves if (c["index"], c["n"], c["files"], c["mode"])
                        == (name, NS[-1], state, mode)]  # fmt: skip
                ax.plot([c["queries"] for c in mine], [c["ms"] for c in mine], **line(*look),
                        markevery=[0, 1, 25, 50, 75, 100])  # fmt: skip
            ax.set_title(f"{NAMES[name]}, {state} files", fontsize=10, color=TEXT)
        row_axes[0].set_ylim(bottom=0)  # shared, so only once the whole row is drawn
        row_axes[0].set_ylabel("ms since the load began", color=TEXT)
    for ax in axes[1]:
        ax.set_xlabel("queries answered (0 = just loaded)", color=TEXT)
    builds = ", ".join(f"{NAMES[name]} {get(rows, index=name, n=NS[-1], files='cold', mode='memory')['build_ms'] / 1e3:.2g} s"
                       for name in INDEXES)  # fmt: skip
    finish(fig, axes, f"Mapping the files moves the reading from the load to the queries "
           f"(N = {NS[-1]:,})", f"Medians of {REPEATS} runs, D = {DIM}, k = {K}, one seed ({SEED}), "
           f"1 thread. The y-axes differ between rows. Building instead: {builds}.\n"
           f"Machine: {machine}", path)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    names = ("persistence", "persistence_curves", "persistence_new_process")
    files = [results / f"{name}.csv" for name in names]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        start = time.perf_counter()
        try:
            for rows, file in zip(run(), files, strict=True):
                save_csv(rows, file)
        finally:
            shutil.rmtree(FOLDER, ignore_errors=True)  # made by this script, ~200 MB
        print(f"\nTotal {time.perf_counter() - start:.0f} s")
    rows, curves, fresh = (load_csv(file) for file in files)  # report what was saved
    report(rows, fresh)
    plot(rows, curves, plots / "persistence.png", machine)
    print(f"\nWrote {', '.join(f.name for f in files)} in {results} and persistence.png in {plots}")


if __name__ == "__main__":
    main()
