"""Bench (step 19): HNSW compiled with Numba against the Python version, then M = 16 against 32.

Questions:
  1. How much faster are building and searching, one query at a time and batched?
  2. Is the graph the same, list by list? Do searches return the same ids?
  3. How does the compiled HNSW compare with brute force and IVF?
  4. E7 preferred M = 32 at equal time, while Python overhead hid the extra vectors it scores.
     Does it still win?

Stages, for each N (1K, 10K, 100K; D = 128, 1,000 queries, seed 0, k = 10, as in E3-E7):
  before/after   clustered data, the default build (M = 16, ef_construction = 100): both versions
                 are built and searched on their own, one after the other, nothing else running.
  M              compiled, M = 16 and 32, clustered and random.
  untimed        distances per query, unreachable nodes and the ef_search = N check, from the
                 Python walk over the compiled graphs, four at a time; compared with E7's file.

Run from the repository root:   python benchmarks/bench_hnsw_fast.py   (about 10 min, half of it
the Python build at 100K). Test the script on 1K vectors: ... --quick. Redraw: ... --replot.
Writes benchmarks/results/hnsw_fast.csv (one row per measured setting), hnsw_fast_builds.csv (one
row per graph) and benchmarks/plots/hnsw_fast.png, hnsw_fast_m.png.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology). It must be set
# before NumPy is imported: OpenBLAS reads it once, when it is loaded.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw import (
    DIM,
    EF_SEARCHES,
    INDEX_STYLE,
    M_STYLE,
    MAKERS,
    MUTED,
    N_QUERIES,
    QUICK,
    SEED,
    TEXT,
    WORKERS,
    K,
    dataset,
    fastest,
    finish,
    front,
    line,
    performance_cores,
    pick,
    quality,
    recall_ticks,
    setting,
)
from bench_ivf_sweep import FLAT_BATCH_REPEATS, SWEEP_CSV, load_csv, plain_log_axis
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.evaluation import (
    add_speedup,
    build_index,
    machine_info,
    measure,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex

NS = [1_000] if QUICK else [1_000, 10_000, 100_000]
M_DEFAULT, EF_CONSTRUCTION = 16, 100
IVF_SETTINGS = [{"nlist": 256, "nprobe": 4}, {"nlist": 1024, "nprobe": 8}]  # E5's best at 100K
TARGETS = [0.90, 0.95, 0.99]


def compile_everything():
    """Run each compiled function once, so that no measurement includes the compiler."""
    index, ds = HNSWIndex(DIM, m=2, ef_construction=4, compiled=True), dataset("random", 200)
    start = time.perf_counter()
    build_index(index, ds)
    index.search_batch(ds.queries[:2], K)
    return time.perf_counter() - start


def built(kind, n, m, compiled):
    """(index, seconds to build it)."""
    index = HNSWIndex(DIM, m=m, ef_construction=EF_CONSTRUCTION, seed=SEED, compiled=compiled)
    return index, build_index(index, dataset(kind, n))


def compare_lists(a, b):
    """How many neighbour lists of two graphs hold other nodes, or the same in another order."""
    lists, other_links, other_order = 0, 0, 0
    for node in range(len(a)):
        for layer in range(a.levels[node] + 1):
            x, y = a.neighbors(node, layer).tolist(), b.neighbors(node, layer).tolist()
            lists += 1
            other_links += set(x) != set(y)
            other_order += x != y and set(x) == set(y)
    return {"lists": lists, "other_links": other_links, "other_order": other_order}


def time_searches(index, kind, build_s):
    """One row per ef_search."""
    ds, rows = dataset(kind, len(index)), []
    for ef in EF_SEARCHES:
        index.ef_search = ef
        params = {"M": index.m, "efc": index.ef_construction, "ef": ef}
        row = measure("hnsw", index, ds, build_s=build_s, k=K, params=params, cache_dir=CACHE_DIR,
                      batch_repeats=5 if index.compiled else 1)  # fmt: skip
        rows.append(row | {"data": kind, "version": "compiled" if index.compiled else "python",
                           "m": index.m, "ef_search": ef, "scored": None})  # fmt: skip
        print(f"  {kind}, {rows[-1]['version']}, M {index.m}, ef_search {ef:>3}: recall@10 "
              f"{row['recall@10']:.4f}, {row['mean_ms']:.3f} ms, {row['batch_qps']:,.0f} QPS batched",
              flush=True)  # fmt: skip
    return rows


def baselines(kind, n):
    """Brute force and, at the largest N, IVF's best settings: measured in the same run."""
    ds, none = dataset(kind, n), {"data": kind, "version": None, "m": None, "ef_search": None}
    jobs = [("flat", FlatIndex(DIM), {})]
    if n == 100_000 and kind == "clustered":
        jobs += [("ivf", IVFIndex(DIM, **s), s) for s in IVF_SETTINGS]
    rows = []
    for name, index, params in jobs:
        build_s = build_index(index, ds)
        repeats = FLAT_BATCH_REPEATS if name == "flat" else 5
        rows.append(measure(name, index, ds, build_s=build_s, k=K, params=params,
                            cache_dir=CACHE_DIR, batch_repeats=repeats) | none | {"scored": None})
        print(f"  {kind}, {name} {params or ''}: recall@10 {rows[-1]['recall@10']:.4f}, "
              f"{rows[-1]['mean_ms']:.3f} ms, {rows[-1]['batch_qps']:,.0f} QPS batched", flush=True)
    return rows


def run(save):
    rows, builds = [], []
    all_cores, fast_core = os.sched_getaffinity(0), {performance_cores()[0]}
    print(f"First call, compiler included: {compile_everything():.1f} s")
    for n in NS:
        print(f"\nN = {n:,}", flush=True)
        os.sched_setaffinity(0, fast_core)  # time everything on the same fast core
        graphs = {}
        for kind in MAKERS:
            new = baselines(kind, n)
            for m, compiled in [(16, False), (16, True), (32, True)]:
                if not compiled and kind == "random":
                    continue  # the Python version is compared on clustered data only
                index, build_s = built(kind, n, m, compiled)
                graphs[kind, m, compiled] = index, build_s
                print(f"  {kind}, {'compiled' if compiled else 'python'}, M {m}: built in "
                      f"{build_s:.2f} s", flush=True)  # fmt: skip
                new += time_searches(index, kind, build_s)
            add_speedup(new)
            for r in new:
                r["batch_speedup"] = r["batch_qps"] / new[0]["batch_qps"]
            rows += new

        # From here on nothing is timed.
        os.sched_setaffinity(0, all_cores)
        before, after = (graphs["clustered", M_DEFAULT, c][0] for c in (False, True))
        same = compare_lists(before.graph, after.graph)
        ds = dataset("clustered", n)
        same["queries_with_other_ids"] = sum(
            int((before.search_batch(ds.queries, K, ef_search=ef)[0]
                 != after.search_batch(ds.queries, K, ef_search=ef)[0]).any(axis=1).sum())
            for ef in EF_SEARCHES
        )  # fmt: skip
        print(f"  python against compiled: {same}", flush=True)
        jobs = [key for key in graphs if key[2]]
        with ProcessPoolExecutor(WORKERS) as pool:
            checked = list(pool.map(quality, [(graphs[key][0], key[0]) for key in jobs]))
        stats = dict(zip(jobs, checked, strict=True))
        for (kind, m, compiled), (index, build_s) in graphs.items():
            at, graph_stats = stats[kind, m, True]  # the Python graph's twin
            version = "compiled" if compiled else "python"
            for r in pick(rows, n=n, data=kind, m=m, version=version):
                r["scored"] = at[r["ef_search"]]["scored"]
            nothing = dict.fromkeys(same)
            compared = same if kind == "clustered" and m == M_DEFAULT and compiled else nothing
            builds.append({"data": kind, "n": n, "m": m, "version": version, "build_s": build_s,
                           "ms_per_insert": 1e3 * build_s / n, "memory_mb": index.nbytes / 1e6,
                           **compared, **graph_stats})  # fmt: skip
        save(rows, builds)


# --- tables --------------------------------------------------------------------------------


def report_before_after(rows, builds):
    print("\nBefore and after (clustered, M = 16, ef_construction = 100)")
    print("| N | | Python | compiled | faster |\n|---:|---|---:|---:|---:|")
    for n in NS:
        a, b = (pick(builds, n=n, data="clustered", m=16, version=v)[0]["build_s"]
                for v in ("python", "compiled"))  # fmt: skip
        print(f"| {n:,} | build, s | {a:.1f} | {b:.2f} | {a / b:.0f}x |")
        for ef in EF_SEARCHES:
            p, c = (pick(rows, n=n, data="clustered", m=16, version=v, ef_search=ef)[0]
                    for v in ("python", "compiled"))  # fmt: skip
            for what, column in (("one at a time", "qps"), ("batched", "batch_qps")):
                print(f"| {n:,} | QPS, ef_search {ef}, {what} | {p[column]:,.0f} | "
                      f"{c[column]:,.0f} | {c[column] / p[column]:.1f}x |")  # fmt: skip


def report_targets(rows, e5):
    print("\nFastest setting per target (compiled HNSW; IVF from E5)")
    print("| data | N | recall@10 >= | HNSW | ms | speedup | batched | IVF | ms | speedup | batched |")
    print("|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|")
    for kind in MAKERS:
        for n in NS:
            for target in TARGETS:
                cells = []
                hnsw = pick(rows, index="hnsw", version="compiled", data=kind, n=n)
                ivf = pick(e5, index="ivf", data=kind, n=n)
                for source, run_rows in ((hnsw, rows), (ivf, e5)):
                    r, b = (fastest(source, target, c) for c in ("qps", "batch_qps"))
                    base = pick(run_rows, index="flat", data=kind, n=n)[0]  # of the same run
                    cells += (["not reached", "-", "-", "-"] if r is None else
                              [setting(r), f"{r['mean_ms']:.3f}",
                               f"{base['mean_ms'] / r['mean_ms']:.2f}x",
                               f"{b['batch_qps'] / base['batch_qps']:.2f}x"])  # fmt: skip
                print(f"| {kind} | {n:,} | {target:.2f} | " + " | ".join(cells) + " |")


def report_m(rows):
    """M = 32 against what M = 16 reaches in the same time, read off its curve (interpolated)."""
    print("\nM = 16 against 32 (compiled)")
    print("| data | N | ef_search | recall 16 | 32 | ms 16 | 32 | scored 16 | 32 | "
          "M = 16 in M = 32's time |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for kind in MAKERS:
        for n in NS:
            small, large = (pick(rows, version="compiled", data=kind, n=n, m=m) for m in (16, 32))
            times, recalls = [r["mean_ms"] for r in small], [r["recall@10"] for r in small]
            for a, b in zip(small, large, strict=True):
                equal = (f"{np.interp(b['mean_ms'], times, recalls):.3f}"
                         if times[0] <= b["mean_ms"] <= times[-1] else "-")  # fmt: skip
                print(f"| {kind} | {n:,} | {a['ef_search']} | {a['recall@10']:.3f} | "
                      f"{b['recall@10']:.3f} | {a['mean_ms']:.3f} | {b['mean_ms']:.3f} | "
                      f"{a['scored']:,.0f} | {b['scored']:,.0f} | {equal} |")  # fmt: skip


def report_against_e7(rows, builds):
    """Same graphs as E7? Its file holds recall, distances and unreachable nodes per graph."""
    e7_rows, e7_builds = (load_csv(RESULTS_DIR / name) for name in ("hnsw.csv", "hnsw_builds.csv"))
    print("\nAgainst E7's files (largest differences; 0 = the same graph as far as they can tell)")
    for b in pick(builds, version="compiled"):
        where = {"data": b["data"], "n": b["n"], "m": b["m"], "ef_construction": EF_CONSTRUCTION}
        old = pick(e7_builds, **where)
        if not old:
            continue  # E7 did not build M = 32 on random data
        new = pick(rows, version="compiled", data=b["data"], n=b["n"], m=b["m"])
        pairs = [(pick(e7_rows, **where, ef_search=r["ef_search"])[0], r) for r in new]
        recall = max(abs(x["recall@10"] - y["recall@10"]) for x, y in pairs)
        scored = max(abs(x["scored"] - y["scored"]) for x, y in pairs)
        print(f"  {b['data']}, {b['n']:,}, M {b['m']}: recall@10 {recall:.4f}, distances per query "
              f"{scored:.3f}, unreachable {b['unreachable0'] - old[0]['unreachable0']:+d} "
              f"(now {b['unreachable0']}), ef_search = N: {b['huge_lost']} lost, "
              f"{b['huge_lost_reachable']} of them reachable")  # fmt: skip


# --- plots ---------------------------------------------------------------------------------


def plot_before_after(rows, builds, e5, n, path, machine):
    """The default graph before and after, between brute force and IVF, at the largest N."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    data = pick(rows, data="clustered", n=n)
    color = INDEX_STYLE["hnsw"][0]
    for ax, column, what in ((axes[0], "qps", "one at a time"), (axes[1], "batch_qps", "batched")):
        ax.axhline(pick(data, index="flat")[0][column], color=MUTED, linestyle="--",
                   linewidth=1.2, label="brute force")  # fmt: skip
        best = front(pick(e5, index="ivf", data="clustered", n=n), column)
        ax.plot([r["recall@10"] for r in best], [r[column] for r in best],
                **line(*INDEX_STYLE["ivf"][:2], "IVF (E5, best settings)"))  # fmt: skip
        hollow = {"markerfacecolor": "white", "markeredgecolor": color, "linestyle": ":"}
        for version, look in (("compiled", {}), ("python", hollow)):
            curve = pick(data, version=version, m=M_DEFAULT)
            ax.plot([r["recall@10"] for r in curve], [r[column] for r in curve],
                    **line(color, "o", f"HNSW, {version}, M = {M_DEFAULT}") | look)  # fmt: skip
            for r in curve:
                if r["recall@10"] < 0.99:  # above that the labels would cover each other
                    ax.annotate(f"ef {r['ef_search']}", (r["recall@10"], r[column]), fontsize=7,
                                color=MUTED, textcoords="offset points", xytext=(5, 4),
                                ha="left")  # fmt: skip
        ax.set(yscale="log", xlabel="recall@10")
        ax.margins(y=0.08)  # room for the label above the highest point
        plain_log_axis(ax.yaxis, lambda v: f"{v:,.0f}")
        recall_ticks(ax, "x")
        ax.set_title(f"clustered, N = {n:,}, {what}", fontsize=10, color=TEXT)
    axes[0].set_ylabel("queries per second (log)", color=TEXT)
    same = pick(builds, data="clustered", n=n, m=M_DEFAULT, version="compiled")[0]
    finish(fig, axes, "HNSW before and after compiling the walk",
           f"{same['other_links']:,} of the {same['lists']:,} neighbour lists hold other links. "
           f"k = {K}, D = {DIM}, {N_QUERIES} queries, one seed ({SEED}), 1 thread.\n"
           f"Machine: {machine}", path)  # fmt: skip


def plot_m(rows, n, path, machine):
    """M = 16 and 32, compiled: recall against time per query."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, kind in zip(axes, MAKERS, strict=True):
        curves = {m: pick(rows, version="compiled", data=kind, n=n, m=m) for m in (16, 32)}
        for m, curve in curves.items():
            other = curves[48 - m]
            xs, ys = [r["mean_ms"] for r in other], [r["recall@10"] for r in other]
            ax.plot([r["mean_ms"] for r in curve], [r["recall@10"] for r in curve],
                    **line(*M_STYLE[m], f"M = {m}"))  # fmt: skip
            for r in curve:
                if r["recall@10"] < 0.995:
                    # Label on the side away from the other curve: above left or below right.
                    above = r["recall@10"] > np.interp(r["mean_ms"], xs, ys)
                    ax.annotate(f"ef {r['ef_search']}", (r["mean_ms"], r["recall@10"]), fontsize=7,
                                color=MUTED, textcoords="offset points",
                                xytext=(-5, 5) if above else (6, -9),
                                ha="right" if above else "left")  # fmt: skip
        ax.set(xscale="log", xlabel="ms per query, one at a time (log)")
        ax.margins(y=0.1)  # room for the labels below the lowest points
        plain_log_axis(ax.xaxis, lambda v: f"{v:g}")
        recall_ticks(ax, "y")
        ax.set_title(f"{kind}, N = {n:,}", fontsize=10, color=TEXT)
    axes[0].set_ylabel("recall@10 (the two axes differ)", color=TEXT)
    finish(fig, axes, "M = 16 against M = 32 with the compiled walk",
           f"ef_construction = {EF_CONSTRUCTION}, k = {K}, D = {DIM}, {N_QUERIES} queries, one seed "
           f"({SEED}), 1 thread.\nMachine: {machine}", path)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    rows_csv, builds_csv = results / "hnsw_fast.csv", results / "hnsw_fast_builds.csv"
    machine, e5 = machine_info(), load_csv(SWEEP_CSV)

    def save(rows, builds):
        save_csv(rows, rows_csv)
        save_csv(builds, builds_csv)

    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        start = time.perf_counter()
        run(save)
        print(f"\nTotal {time.perf_counter() - start:.0f} s")
    rows, builds = load_csv(rows_csv), load_csv(builds_csv)  # report what was saved
    plot_before_after(rows, builds, e5, NS[-1], plots / "hnsw_fast.png", machine)
    plot_m(rows, NS[-1], plots / "hnsw_fast_m.png", machine)
    report_before_after(rows, builds)
    report_targets(rows, e5)
    report_m(rows)
    if not QUICK:  # E7 used 1,000 queries
        report_against_e7(rows, builds)
    print(f"\nWrote {rows_csv.name} and {builds_csv.name} in {results}, 2 plots in {plots}")


if __name__ == "__main__":
    main()
