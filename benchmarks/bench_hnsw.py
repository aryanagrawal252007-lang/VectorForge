"""Bench (step 18): HNSW parameter sweep, M x ef_construction x ef_search on 1K, 10K, 100K vectors.

Questions:
  1. How do recall@10 and speed trade off as ef_search grows, for M = 8, 16 and 32?
  2. For a target recall@10 of 0.90, 0.95 or 0.99, which setting is fastest, and how much
     faster than brute force and IVF is it, one query at a time and batched?
  3. What do M and ef_construction cost in build time and memory, and what do they buy?
  4. The Check: with ef_search = N, is every true neighbour found unless it is unreachable?

Grid: the settings are varied one at a time around the default (M = 16, ef_construction = 100),
see BUILDS; random data, a control, gets the default build only. Each graph is searched at every
ef_search. D = 128, 1,000 queries, seed 0, k = 10: the data of E3-E6. IVF's numbers come from E5
(ivf_sweep.csv); one IVF setting is measured again here to check that they still hold.

For each N, three stages:
  build     1K and 10K one graph at a time. The largest N four at a time, each on its own
            performance core, to save about 15 minutes. Sharing the memory and the cache slows
            them down, so crowding() measures by how much.
  quality   recall, distances per query, unreachable nodes: no clock, so also in parallel.
  timing    every query timing, in this process, with nothing else running.

Run from the repository root:   python benchmarks/bench_hnsw.py   (about 20 min)
Test the script on 1K vectors and 200 queries, writing to .cache/quick:   ... --quick   (40 s)
Measure one size again, keeping the saved rows of the others:   ... --only 10000   (5 min)
Redraw the plots and tables from the saved CSVs, without measuring:   ... --replot
Why recall stops short of 1.0 on some 100K graphs, untimed:   ... --investigate   (about 6 min)
Writes benchmarks/results/hnsw.csv (one row per measured setting), hnsw_builds.csv (one row per
graph), hnsw_stuck.csv (--investigate), and benchmarks/plots/hnsw_sweep.png, hnsw_vs_ivf.png,
hnsw_build.png.
"""

import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw_select import graph_stats, walk, with_labels
from bench_ivf_sweep import (
    FLAT_BATCH_REPEATS,
    MUTED,
    N_COLORS,
    SWEEP_CSV,
    TARGETS,
    TEXT,
    load_csv,
    plain_log_axis,
    style,
)
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR
from matplotlib.ticker import FixedLocator, NullLocator

from vectorforge.datasets import make_clustered, make_random
from vectorforge.evaluation import (
    GT_K,
    RECALL_KS,
    ROW_FIELDS,
    add_speedup,
    build_index,
    evaluate,
    ground_truth,
    latency_stats,
    machine_info,
    recall_at_k,
    save_csv,
    time_queries,
)
from vectorforge.indexes.base import MISSING_ID
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex

NS = [1_000, 10_000, 100_000]
EF_SEARCHES = [10, 20, 50, 100, 200, 400]
MS, EF_CONSTRUCTIONS = [8, 16, 32], [50, 100, 200]
DEFAULT_M, DEFAULT_EFC = 16, 100
# (data, M, ef_construction), slowest first: four at a time, the long ones must not start last.
BUILDS = [
    ("clustered", 16, 200), ("random", 16, 100), ("clustered", 32, 100),
    ("clustered", 16, 100), ("clustered", 8, 100), ("clustered", 16, 50),
]  # fmt: skip
QUICK = "--quick" in sys.argv[1:]  # tests the script itself: 1K vectors, 200 queries
DIM, N_QUERIES, SEED, K = 128, 200 if QUICK else 1000, 0, 10
MAKERS = {"clustered": make_clustered, "random": make_random}
WORKERS = 4
HUGE_QUERIES = {1_000: 200, 10_000: 100, 100_000: 20}  # ef_search = N: up to ~1 s per query
IVF_CHECK = {"nlist": 256, "nprobe": 4}  # E5's best setting on clustered 100K
# HNSW searches a batch one query at a time, so from ef_search 100 on (1.5 ms or more per query) 200
# queries are enough to time a batch; they repeat work that time_queries has already timed.
SMALL_BATCH, SMALL_BATCH_FROM_EF = 200, 100
COOL_DOWN_S = 60  # after minutes of parallel builds a laptop CPU is hot, and slower


def dataset(kind, n):
    return MAKERS[kind](n, DIM, n_queries=N_QUERIES, seed=SEED)


# --- worker processes: building and quality ------------------------------------------------


def performance_cores():
    """One logical CPU per performance core, at most WORKERS of them.

    This machine's CPU mixes fast and slow cores: a build that lands on a slow one would look
    slower for no reason of its own. Two logical CPUs share each fast core, so take only one.
    """
    try:
        text = Path("/sys/devices/cpu_core/cpus").read_text()  # Linux, hybrid Intel CPUs only
    except OSError:
        return sorted(os.sched_getaffinity(0))[:WORKERS]
    cores = {}
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        for cpu in range(int(first), int(last or first) + 1):
            core = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id").read_text()
            cores.setdefault(core, cpu)
    return list(cores.values())[:WORKERS]


def pin(cores):
    """Pool initializer: this worker takes one core from the queue and stays on it."""
    os.sched_setaffinity(0, {cores.get()})


def build(job):
    """Build one graph; return it with its build time in seconds."""
    n, (kind, m, ef_construction) = job
    # E7 measured the Python version; the compiled one (step 19) is measured in bench_hnsw_fast.
    index = HNSWIndex(DIM, m=m, ef_construction=ef_construction, seed=SEED, compiled=False)
    return index, build_index(index, dataset(kind, n))


def insert_more(job):
    """Seconds to insert the queries, as new vectors, into a copy of a finished graph."""
    index, kind = job
    ds, n = dataset(kind, len(index)), len(index)
    start = time.perf_counter()
    index.add(np.arange(n, n + ds.n_queries), ds.queries)
    return time.perf_counter() - start


def crowding(pool, index, kind):
    """How many times slower an insertion is when WORKERS builds run at once.

    The same insertions (one per query vector) at full size: on one core alone (before and after), then on every
    core at the same time.
    """
    job = (index, kind)
    before = pool.submit(insert_more, job).result()
    together = list(pool.map(insert_more, [job] * WORKERS))
    after = pool.submit(insert_more, job).result()
    return float(np.mean(together) / np.mean([before, after]))


def huge_ef(index, ds, true_ids):
    """The Check. With ef_search = N the search is exact among the nodes it can reach.

    Returns the true top-10 neighbours it still misses, and how many of those a BFS from the
    same starting node does reach: that second number must be 0.
    """
    lost, lost_reachable, n_queries = 0, 0, HUGE_QUERIES[ds.n]
    for query, true in zip(ds.queries[:n_queries], true_ids[:n_queries, :K], strict=True):
        start, rows, _ = walk(index, query, ds.n)
        missing = np.setdiff1d(true, rows[:K])
        if len(missing):
            lost += len(missing)
            lost_reachable += int(np.isin(missing, index.graph.reachable(0, start)).sum())
    return {"huge_true": n_queries * K, "huge_lost": lost, "huge_lost_reachable": lost_reachable}


def quality(job):
    """Everything about one graph that needs no clock: ({ef_search: recalls, ids}, graph)."""
    index, kind = job
    ds = dataset(kind, len(index))
    true_ids, _ = ground_truth(ds, GT_K, CACHE_DIR)
    found, scored = {}, {}
    for ef in EF_SEARCHES:
        walks = [walk(index, query, ef) for query in ds.queries]
        found[ef] = np.full((ds.n_queries, ef), MISSING_ID)
        for i, (_, rows, _) in enumerate(walks):
            found[ef][i, : len(rows)] = rows
        scored[ef] = float(np.mean([count for _, _, count in walks]))
    # A search for k neighbours uses ef = max(ef_search, k), so recall@100 at a small ef_search
    # is that of the walk with ef = 100.
    at = {ef: {f"recall@{k}": recall_at_k(found[max(ef, k)], true_ids, k) for k in RECALL_KS}
              | {"scored": scored[ef], "ids": found[ef][:, :K]} for ef in EF_SEARCHES}  # fmt: skip
    return at, graph_stats(index.graph, true_ids[:, :K]) | huge_ef(index, ds, true_ids)


# --- timing: this process, nothing else running ----------------------------------------------


def time_hnsw(index, ds, ef, build_s, known):
    """One row for one ef_search. The timed batch must return the ids found untimed."""
    index.ef_search = ef
    single = latency_stats(time_queries(index, ds.queries, K))
    batch = ds.queries[:SMALL_BATCH] if ef >= SMALL_BATCH_FROM_EF else ds.queries
    start = time.perf_counter()
    found, _ = index.search_batch(batch, K)
    batch_s = time.perf_counter() - start
    assert np.array_equal(found, known["ids"][: len(batch)]), "timed and untimed results differ"
    row = {
        "index": "hnsw", "params": f"M={index.m};efc={index.ef_construction};ef={ef}",
        "dataset": ds.name, "n": ds.n, "dim": ds.dim, "metric": ds.metric,
        "k": K, "n_queries": ds.n_queries, **{f"recall@{k}": known[f"recall@{k}"]
                                              for k in RECALL_KS},
        **single, "batch_qps": len(batch) / batch_s, "build_s": build_s,
        "memory_mb": index.nbytes / 1e6, "speedup": float("nan"),
    }  # fmt: skip
    assert tuple(row) == ROW_FIELDS
    return row


def time_dataset(kind, n, graphs, check_ivf):
    """Brute force, IVF's check setting, then every graph at every ef_search: rows of hnsw.csv."""
    ds = dataset(kind, n)
    none = {"m": None, "ef_construction": None, "ef_search": None}
    flat = FlatIndex(DIM)
    rows = [evaluate("flat", flat, ds, k=K, cache_dir=CACHE_DIR,
                     batch_repeats=FLAT_BATCH_REPEATS) | {"data": kind, **none, "scored": n}]
    print(f"\n{kind}, N = {n:,}: brute force {rows[0]['mean_ms']:.3f} ms per query, "
          f"{rows[0]['batch_qps']:,.0f} QPS batched", flush=True)  # fmt: skip
    if check_ivf:
        rows.append(evaluate("ivf", IVFIndex(DIM, **IVF_CHECK), ds, k=K, params=IVF_CHECK,
                             cache_dir=CACHE_DIR) | {"data": kind, **none, "scored": None})
    for (_, m, efc), index, build_s, at in graphs:
        index.search_batch(ds.queries[:20], K)  # warm-up: this copy just arrived from a worker
        for ef in EF_SEARCHES:
            row = time_hnsw(index, ds, ef, build_s, at[ef])
            rows.append(row | {"data": kind, "m": m, "ef_construction": efc, "ef_search": ef,
                               "scored": at[ef]["scored"]})
            print(f"  M {m:>2}, ef_construction {efc:>3}, ef_search {ef:>3}: recall@10 "
                  f"{row['recall@10']:.4f}, {at[ef]['scored']:>6,.0f} distances, "
                  f"{row['mean_ms']:.3f} ms ({rows[0]['mean_ms'] / row['mean_ms']:.2f}x)",
                  flush=True)  # fmt: skip
    again = latency_stats(time_queries(flat, ds.queries, K))["mean_ms"]
    print(f"  brute force again: {again:.3f} ms ({again / rows[0]['mean_ms'] - 1:+.0%})")
    add_speedup(rows)
    for r in rows:
        r["batch_speedup"] = r["batch_qps"] / rows[0]["batch_qps"]
        r["flat_again_ms"] = again
    return rows


def run(ns, save):
    """All stages for each N; save(rows, builds) after each N, so a crash loses only one."""
    rows, builds = [], []
    cores, fast = multiprocessing.get_context().SimpleQueue(), performance_cores()
    for worker in range(WORKERS):
        cores.put(fast[worker % len(fast)])  # one entry per worker, even with fewer cores
    with ProcessPoolExecutor(WORKERS, initializer=pin, initargs=(cores,)) as pool:
        for n in ns:
            start, jobs = time.perf_counter(), [(n, spec) for spec in BUILDS]
            largest = QUICK or n == NS[-1]
            if largest:
                built = list(pool.map(build, jobs))
            else:
                built = [pool.submit(build, job).result() for job in jobs]  # one at a time
            print(f"\nN = {n:,}: {len(jobs)} graphs built in {time.perf_counter() - start:.0f} s "
                  f"({f'{WORKERS} at a time' if largest else 'one at a time'}): "
                  + ", ".join(f"{s:.1f}" for _, s in built), flush=True)  # fmt: skip
            default = BUILDS.index(("clustered", DEFAULT_M, DEFAULT_EFC))
            crowd = 1.0
            if largest:
                crowd = crowding(pool, built[default][0], "clustered")
                print(f"  an insertion is {crowd:.2f}x slower with {WORKERS} builds running",
                      flush=True)  # fmt: skip

            checked = list(pool.map(quality, [(index, spec[0]) for (index, _), spec
                                              in zip(built, BUILDS, strict=True)]))  # fmt: skip
            for (kind, m, efc), (index, build_s), (_, stats) in zip(
                BUILDS, built, checked, strict=True
            ):
                builds.append({
                    "data": kind, "n": n, "m": m, "ef_construction": efc, "build_s": build_s,
                    "crowding": crowd, "ms_per_insert": 1e3 * build_s / n,
                    "memory_mb": index.nbytes / 1e6,
                    "graph_bytes_per_vector": index.graph.nbytes / n, **stats,
                })  # fmt: skip
            if n == 100_000:
                print(f"  waiting {COOL_DOWN_S} s for the CPU to cool", flush=True)
                time.sleep(COOL_DOWN_S)
            for kind in MAKERS:
                graphs = [(spec, index, build_s, at) for spec, (index, build_s), (at, _)
                          in zip(BUILDS, built, checked, strict=True) if spec[0] == kind]
                rows += time_dataset(kind, n, graphs, check_ivf=largest)
            save(rows, builds)
            print(f"N = {n:,} done in {time.perf_counter() - start:.0f} s", flush=True)
    return rows, builds


# --- why recall stops short of 1.0: --investigate --------------------------------------------------

STUCK_BUILDS = [("clustered", 16, 100), ("clustered", 8, 100), ("clustered", 16, 50)]
STUCK_EFS = [100, 400, 1600]


def stuck(job):
    """Does a graph lose whole queries (stuck in a wrong cluster) or single neighbours?

    A query is stuck when its nearest result comes from another cluster than the query. The
    clusters are far apart, so its true neighbours are then all missed.
    """
    index, _ = build(job)
    n, (_, m, efc) = job
    ds, labels, query_labels = with_labels(n, 100)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    lists = [index.graph.neighbors(node, 0) for node in range(n)]
    links = np.concatenate(lists)
    crossing = labels[links] != labels[np.repeat(np.arange(n), [len(nb) for nb in lists])]
    reached = np.zeros(n, dtype=bool)
    reached[index.graph.reachable(0)] = True
    rows = []
    for ef in STUCK_EFS:
        walks = [walk(index, query, ef) for query in ds.queries]
        recall = np.array([np.isin(t, rows_[:K]).mean()
                           for t, (_, rows_, _) in zip(true, walks, strict=True)])  # fmt: skip
        starts = labels[[start for start, _, _ in walks]]
        wrong = labels[[found[0] for _, found, _ in walks]] != query_labels
        rows.append({
            "n": n, "m": m, "ef_construction": efc, "ef_search": ef,
            "cross_cluster_links0": float(crossing.mean()),
            "recall@10": float(recall.mean()), "queries": len(recall),
            "starts_elsewhere": int((starts != query_labels).sum()), "stuck": int(wrong.sum()),
            "stuck_that_started_elsewhere": int((wrong & (starts != query_labels)).sum()),
            "stuck_true_nbrs_reachable": float(reached[true[wrong]].mean()) if wrong.any() else None,
            "recall@10_stuck": float(recall[wrong].mean()) if wrong.any() else None,
            "recall@10_not_stuck": float(recall[~wrong].mean()),
        })  # fmt: skip
    return rows


def investigate(n, path):
    with ProcessPoolExecutor(len(STUCK_BUILDS)) as pool:  # nothing here is timed
        found = pool.map(stuck, [(n, spec) for spec in STUCK_BUILDS])
        rows = [row for graph_rows in found for row in graph_rows]
    save_csv(rows, path)
    for r in rows:
        print(", ".join(f"{key} {value:.4g}" if isinstance(value, float) else f"{key} {value}"
                        for key, value in r.items()))  # fmt: skip


# --- tables ------------------------------------------------------------------------------------


def pick(rows, **where):
    """The rows whose columns have these values, e.g. pick(rows, index="hnsw", n=1_000)."""
    return [r for r in rows if all(r[key] == value for key, value in where.items())]


def fastest(rows, target, column):
    """The row with the highest `column` (qps or batch_qps) among those reaching target."""
    return max((r for r in rows if r["recall@10"] >= target), key=lambda r: r[column],
               default=None)  # fmt: skip


def setting(r):
    """'16/100/50' = M/ef_construction/ef_search for HNSW; '256/4' = nlist/nprobe for IVF."""
    return "/".join(part.split("=")[1] for part in r["params"].split(";"))


def report_baselines(rows, e5):
    print("\nBrute force, and one IVF setting measured again to compare with E5")
    for r in pick(rows, index="flat") + pick(rows, index="ivf"):
        old = next(o for o in pick(e5, index=r["index"], data=r["data"], n=r["n"])
                   if (o["params"] or "") == (r["params"] or ""))  # fmt: skip
        print(f"  {r['data']:>9} {r['n']:>7,} {r['index']:>4} {r['params'] or '':<18} "
              f"{r['mean_ms']:.3f} ms (E5: {old['mean_ms']:.3f}), {r['batch_qps']:>8,.0f} QPS "
              f"batched (E5: {old['batch_qps']:,.0f}); brute force after the run "
              f"{r['flat_again_ms']:.3f} ms")  # fmt: skip


def report_builds(builds):
    print("\nThe graphs. 'x alone' = how much sharing the machine slowed the build; 'lost' = true "
          "top-10 neighbours missed at ef_search = N, and how many of those were reachable")
    print(f"{'data':>9} {'N':>7} {'M':>2} {'efc':>3} | {'build s':>7} {'ms/ins':>6} {'x alone':>7} "
          f"| {'graph B/vec':>11} {'MB':>5} {'links':>5} | {'unreached':>9} {'upper':>5} "
          f"{'no in':>5} {'true nbrs':>9} | {'lost':>10} {'reachable':>9}")  # fmt: skip
    for b in builds:
        print(f"{b['data']:>9} {b['n']:>7,} {b['m']:>2} {b['ef_construction']:>3} | "
              f"{b['build_s']:>7.1f} {b['ms_per_insert']:>6.2f} {b['crowding']:>7.2f} | "
              f"{b['graph_bytes_per_vector']:>11.0f} {b['memory_mb']:>5.1f} "
              f"{b['mean_degree0']:>5.1f} | {b['unreachable0']:>9} {b['unreachable_upper']:>5} "
              f"{b['no_in_links0']:>5} {100 * b['true_nbrs_unreachable']:>8.3f}% | "
              f"{b['huge_lost']:>3} of {b['huge_true']:<4,} "
              f"{b['huge_lost_reachable']:>8}")  # fmt: skip


def report_curves(rows, ns):
    """recall@10 / ms per query / speedup over brute force at every ef_search, one column a graph."""
    for n in ns:
        print(f"\nN = {n:,}: recall@10, ms per query, speedup over brute force")
        graphs = [(kind, m, efc) for kind, m, efc in sorted(BUILDS)]
        print(f"{'ef_search':>9} | " + " | ".join(
            f"{f'{kind} {m}/{efc}':<20}" for kind, m, efc in graphs))  # fmt: skip
        for ef in EF_SEARCHES:
            cells = []
            for kind, m, efc in graphs:
                (r,) = pick(rows, index="hnsw", n=n, data=kind, m=m, ef_construction=efc,
                            ef_search=ef)  # fmt: skip
                cells.append(f"{r['recall@10']:.4f} {r['mean_ms']:>6.3f} {r['speedup']:>5.2f}x")
            print(f"{ef:>9} | " + " | ".join(cells))


def report_targets(rows, e5, ns):
    print("\nFastest setting reaching each recall@10 target: M/ef_construction/ef_search, or "
          "nlist/nprobe for IVF (from E5)")
    print(f"{'':>9} {'':>7} {'':>6} {'':>5} | {'one query at a time':<40} | batched")
    print(f"{'data':>9} {'N':>7} {'target':>6} {'index':>5} | {'setting':>10} {'R@10':>6} "
          f"{'ms':>6} {'p95':>6} {'speedup':>8} | {'setting':>10} {'QPS':>8} {'speedup':>8}")
    for n in ns:
        for kind in MAKERS:
            for target in TARGETS:
                for index, source in (("hnsw", rows), ("ivf", e5)):
                    mine = pick(source, index=index, data=kind, n=n)
                    head = f"{kind:>9} {n:>7,} {target:>6.2f} {index:>5} | "
                    s, b = (fastest(mine, target, c) for c in ("qps", "batch_qps"))
                    if s is None:
                        best = max(r["recall@10"] for r in mine)
                        print(f"{head}not reached (best {best:.3f})")
                        continue
                    print(f"{head}{setting(s):>10} {s['recall@10']:>6.4f} {s['mean_ms']:>6.3f} "
                          f"{s['p95_ms']:>6.3f} {s['speedup']:>7.2f}x | {setting(b):>10} "
                          f"{b['batch_qps']:>8,.0f} {b['batch_speedup']:>7.2f}x")


# --- plots ---------------------------------------------------------------------------------------

# The validated categorical palette of the other plots; marker shape is the second encoding.
M_STYLE = {8: ("#257de0", "o"), 16: ("#f47230", "s"), 32: ("#00b894", "^")}
INDEX_STYLE = {"hnsw": ("#257de0", "o", "HNSW"), "ivf": ("#f47230", "s", "IVF")}
N_MARKERS = {1_000: "o", 10_000: "s", 100_000: "^"}


def line(color, marker, label):
    return {"color": color, "marker": marker, "label": label, "linewidth": 1.6, "markersize": 6,
            "markeredgecolor": "white", "markeredgewidth": 0.8}  # fmt: skip


def ticks_at(axis, values):
    """Ticks exactly at the measured settings, on a log axis."""
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(lambda v, _: f"{v:g}")
    axis.set_minor_locator(NullLocator())


def recall_ticks(ax, axis):
    """No tick above recall 1.0, which matplotlib adds for its margin."""
    low, high = getattr(ax, f"get_{axis}lim")()
    ticks = getattr(ax, f"get_{axis}ticks")()
    getattr(ax, f"set_{axis}ticks")([t for t in ticks if low <= t <= 1 + 1e-9])
    getattr(ax, f"set_{axis}lim")(low, high)


def finish(fig, axes, title, note, path, columns=4):
    """One shared legend on top, one footer, saved to path."""
    legend = {}
    for ax in np.ravel(axes):
        style(ax)
        handles, labels = ax.get_legend_handles_labels()
        legend |= dict(zip(labels, handles, strict=True))
    fig.legend(legend.values(), legend.keys(), loc="upper center", ncol=columns, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.955))  # fmt: skip
    fig.suptitle(title, color=TEXT)
    fig.text(0.5, 0.005, note, ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.045, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(rows, ns, path, machine):
    """Clustered data, one curve per M. Top: recall at equal ef_search. Bottom: against speed."""
    fig, axes = plt.subplots(2, len(ns), figsize=(max(12, 4.7 * len(ns)), 8.4),
                             squeeze=False)  # fmt: skip
    for (top, bottom), n in zip(axes.T, ns, strict=True):
        (base,) = pick(rows, index="flat", data="clustered", n=n)
        bottom.axhline(base["qps"], color=MUTED, linestyle="--", linewidth=1.2,
                       label="brute force")  # fmt: skip
        for m in MS:
            mine = pick(rows, index="hnsw", data="clustered", n=n, m=m,
                        ef_construction=DEFAULT_EFC)  # fmt: skip
            recall = [r["recall@10"] for r in mine]
            look = line(*M_STYLE[m], f"M = {m}")
            top.plot([r["ef_search"] for r in mine], recall, **look)
            bottom.plot(recall, [r["qps"] for r in mine], **look)
        top.set(xscale="log")
        ticks_at(top.xaxis, EF_SEARCHES)
        bottom.set(yscale="log")
        plain_log_axis(bottom.yaxis, lambda v: f"{v:,.0f}")
        recall_ticks(top, "y")
        recall_ticks(bottom, "x")
        top.set_title(f"clustered, N = {n:,}", fontsize=10, color=TEXT)
        top.set_xlabel("ef_search (log)", color=TEXT)
        bottom.set_xlabel("recall@10", color=TEXT)
    axes[0, 0].set_ylabel("recall@10", color=TEXT)
    axes[1, 0].set_ylabel("queries per second, one at a time (log)", color=TEXT)
    finish(fig, axes, f"HNSW: what M buys, at equal ef_search (top) and against speed (bottom) "
           f"(ef_construction = {DEFAULT_EFC}, k = {K})",
           f"Points are ef_search {', '.join(map(str, EF_SEARCHES))}. Bottom: above the dashed "
           f"line = faster than brute force. The recall axes differ between columns.\nD = {DIM}, "
           f"{N_QUERIES} queries, one seed ({SEED}). Machine: {machine}", path)  # fmt: skip


def front(rows, column):
    """The settings no other setting beats on both recall@10 and speed, slowest first."""
    kept = []
    for r in sorted(rows, key=lambda r: (-r["recall@10"], -r[column])):
        if not kept or r[column] > kept[-1][column]:
            kept.append(r)
    return kept


def plot_vs_ivf(rows, e5, n, path, machine):
    """The best settings of each index at the largest N. Top: one at a time. Bottom: batched."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))
    for j, kind in enumerate(MAKERS):
        (base,) = pick(rows, index="flat", data=kind, n=n)
        for ax, column, what in ((axes[0, j], "qps", "one at a time"),
                                 (axes[1, j], "batch_qps", "batched")):  # fmt: skip
            ax.axhline(base[column], color=MUTED, linestyle="--", linewidth=1.2,
                       label="brute force")  # fmt: skip
            for index, source in (("hnsw", rows), ("ivf", e5)):
                best = front(pick(source, index=index, data=kind, n=n), column)
                ax.plot([r["recall@10"] for r in best], [r[column] for r in best],
                        **line(*INDEX_STYLE[index]))  # fmt: skip
                for r, dy in ((best[-1], 7), (best[0], -13)):  # fastest above, slowest below
                    ax.annotate(setting(r), (r["recall@10"], r[column]), fontsize=7, color=MUTED,
                                textcoords="offset points", xytext=(0, dy), ha="center")
            ax.set(yscale="log")
            ax.margins(y=0.09)  # room for the labels below the slowest points
            plain_log_axis(ax.yaxis, lambda v: f"{v:,.0f}")
            recall_ticks(ax, "x")
            ax.set_title(f"{kind}, N = {n:,}, {what}", fontsize=10, color=TEXT)
        axes[1, j].set_xlabel("recall@10", color=TEXT)
    axes[0, 0].set_ylabel("queries per second (log)", color=TEXT)
    axes[1, 0].set_ylabel("queries per second (log)", color=TEXT)
    finish(fig, axes, f"HNSW against IVF at N = {n:,}: the best settings of each (k = {K})",
           "Labels: M/ef_construction/ef_search, nlist/nprobe. IVF from E5 (21 settings per data "
           "set); HNSW: 30 settings on clustered data, 6 on random.\nD = "
           f"{DIM}, {N_QUERIES} queries, one seed ({SEED}). Machine: {machine}", path)  # fmt: skip


def plot_build(rows, builds, ns, path, machine):
    """What M and ef_construction cost, and what ef_construction buys."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.8))
    (time_m, time_efc), (memory, gain) = axes
    clustered = pick(builds, data="clustered")
    for n in ns:
        look = line(N_COLORS[n], N_MARKERS[n], f"N = {n:,}")
        by_m = sorted(pick(clustered, n=n, ef_construction=DEFAULT_EFC), key=lambda b: b["m"])
        by_efc = sorted(pick(clustered, n=n, m=DEFAULT_M), key=lambda b: b["ef_construction"])
        time_m.plot([b["m"] for b in by_m], [b["build_s"] for b in by_m], **look)
        time_efc.plot([b["ef_construction"] for b in by_efc], [b["build_s"] for b in by_efc],
                      **look)  # fmt: skip
        memory.plot([b["m"] for b in by_m], [b["graph_bytes_per_vector"] for b in by_m], **look)
        low = pick(rows, index="hnsw", data="clustered", n=n, m=DEFAULT_M, ef_search=10)
        low.sort(key=lambda r: r["ef_construction"])
        gain.plot([r["ef_construction"] for r in low], [r["recall@10"] for r in low], **look)
    for ax, values, name in ((time_m, MS, "M"), (memory, MS, "M"),
                             (time_efc, EF_CONSTRUCTIONS, "ef_construction"),
                             (gain, EF_CONSTRUCTIONS, "ef_construction")):  # fmt: skip
        ax.set(xscale="log")
        ticks_at(ax.xaxis, values)
        ax.set_xlabel(f"{name} (log)", color=TEXT)
    for ax in (time_m, time_efc):
        ax.set(yscale="log")
        plain_log_axis(ax.yaxis, lambda v: f"{v:g}")
        ax.set_ylabel("build time, s (log)", color=TEXT)
    memory.set_ylim(bottom=0)
    memory.set_ylabel("graph, bytes per vector", color=TEXT)
    gain.set_ylabel("recall@10 at ef_search = 10", color=TEXT)
    time_m.set_title(f"Build time against M (ef_construction = {DEFAULT_EFC})", fontsize=10)
    time_efc.set_title(f"Build time against ef_construction (M = {DEFAULT_M})", fontsize=10)
    memory.set_title(f"Memory: links, on top of the vectors' {DIM * 4 + 12} bytes", fontsize=10)
    gain.set_title(f"What ef_construction buys (M = {DEFAULT_M})", fontsize=10)
    crowd = max(b["crowding"] for b in builds)
    finish(fig, axes, "HNSW: what the build settings cost (clustered data)",
           f"N = {ns[-1]:,} was built {WORKERS} graphs at a time, which makes an insertion "
           f"{crowd:.2f}x slower than alone.\nD = {DIM}, one seed ({SEED}). Machine: {machine}",
           path)  # fmt: skip


def main():
    ns = NS[:1] if QUICK else NS
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    rows_csv, builds_csv = results / "hnsw.csv", results / "hnsw_builds.csv"

    def save(rows, builds):
        """Replace the saved rows of the sizes just measured; keep those of the other sizes."""
        for new, path in ((rows, rows_csv), (builds, builds_csv)):
            measured = {r["n"] for r in new}
            old = load_csv(path) if path.exists() else []
            kept = [r for r in old if r["n"] not in measured]
            save_csv(sorted(kept + new, key=lambda r: r["n"]), path)

    if "--investigate" in sys.argv[1:]:
        investigate(ns[-1], results / "hnsw_stuck.csv")
        return
    machine, e5 = machine_info(), load_csv(SWEEP_CSV)
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        start = time.perf_counter()
        only = sys.argv.index("--only") + 1 if "--only" in sys.argv else None
        run([int(sys.argv[only])] if only else ns, save)
        print(f"\nTotal {time.perf_counter() - start:.0f} s")
    # Always report from the files, so what is printed is what was saved.
    rows, builds = load_csv(rows_csv), load_csv(builds_csv)
    plot_sweep(rows, ns, plots / "hnsw_sweep.png", machine)
    plot_vs_ivf(rows, e5, ns[-1], plots / "hnsw_vs_ivf.png", machine)
    plot_build(rows, builds, ns, plots / "hnsw_build.png", machine)
    report_baselines(rows, e5)
    report_builds(builds)
    report_curves(rows, ns)
    report_targets(rows, e5, ns)
    print(f"\nWrote {rows_csv.name} and {builds_csv.name} in {results}, 3 plots in {plots}")


if __name__ == "__main__":
    main()
