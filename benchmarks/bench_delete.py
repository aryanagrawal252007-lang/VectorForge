"""Bench (step 21): deleting vectors, repairing the HNSW graph, compacting, inserting.

Questions:
  1. How do recall@10 and query time change with 0-40% deleted, right after the delete, after
     compact(), and in an index built again from what is left?
  2. Does linking back in HNSW's repair pay off, for more than one seed?
  3. How long do deletes and compaction take, and how fast are inserts?

Deletes are at random, or whole clusters: then many queries lose all their near neighbours at once.
After every delete the exact answers are computed again, on the live vectors only. "Unreachable"
counts the live nodes that no walk on layer 0 can get to from the entry point.

Clustered data (100 clusters), D = 128, seed 0, k = 10, default settings, HNSW compiled.
  deletes     every index, N = 10K and 100K. Each row starts from a copy of the same built index,
              deletes once with auto_compact=False, is measured, compacted and measured again.
  link back   HNSW at the largest N with four seeds, with and without, and built again. Recall only,
              so four at a time.
  speed       deleting 1 to 10,000 ids at once, and inserting one by one or 1,000 at a time.

Run from the repository root:   python benchmarks/bench_delete.py   (about 3 min)
Test the script on 2K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/delete.csv, delete_link_back.csv, delete_speed.csv and
benchmarks/plots/delete.png.
"""

import copy
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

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
    WORKERS,
    K,
    dataset,
    finish,
    line,
    performance_cores,
    pick,
)
from bench_ivf_sweep import load_csv
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.datasets import gaussian_mixture
from vectorforge.engine import INDEXES
from vectorforge.evaluation import (
    build_index,
    latency_stats,
    machine_info,
    recall_at_k,
    save_csv,
    time_queries,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex

NS = [2_000] if QUICK else [10_000, 100_000]
SHARES = [0.0, 0.05, 0.10, 0.20, 0.40]
KINDS = ("random", "clusters")
SEEDS = [0, 1, 2, 3]
N_TIMED = {"flat": 200, "ivf": 1_000, "hnsw": 1_000}  # brute force takes ~3 ms per query
NAMES = {"flat": "brute force", "ivf": "IVF", "hnsw": "HNSW"}


# --- what to delete, and what is then right ------------------------------------------------------


def labels(n):
    """(cluster of every vector, cluster of every query) of dataset("clustered", n).

    make_clustered does not return them, so draw everything again in the same order.
    """
    rng = np.random.default_rng(SEED)
    centres = rng.standard_normal((100, DIM), dtype=np.float32)
    vectors, of_vectors = gaussian_mixture(n, centres, 0.5, rng)
    _, of_queries = gaussian_mixture(N_QUERIES, centres, 0.5, rng)
    if not np.array_equal(vectors, dataset("clustered", n).vectors):
        raise RuntimeError("make_clustered draws its data in another way now")
    return of_vectors, of_queries


class Case:
    """One delete: which rows go, which queries lose their cluster, and the exact answers."""

    def __init__(self, n, kind, share):
        self.n, self.kind, self.share = n, kind, share
        rng, ds = np.random.default_rng(SEED + 1), dataset("clustered", n)
        of_vectors, of_queries = labels(n)
        # The same random order for every share: 10% contains the 5%.
        self.lost = np.zeros(N_QUERIES, dtype=bool)
        if kind == "random":
            self.dead = rng.permutation(n)[: round(share * n)]
        else:
            chosen = rng.permutation(100)[: round(share * 100)]
            self.dead = np.flatnonzero(np.isin(of_vectors, chosen))
            self.lost = np.isin(of_queries, chosen)
        self.live = np.setdiff1d(np.arange(n), self.dead)
        exact = FlatIndex(DIM)
        exact.build(self.live, ds.vectors[self.live])  # never saw the deleted vectors
        self.truth = exact.search_batch(ds.queries, K)[0]

    def quality(self, index):
        """Recall over all queries, and split by whether the query's own cluster is gone."""
        ids = index.search_batch(dataset("clustered", self.n).queries, K)[0]
        if np.isin(ids, self.dead).any():
            raise RuntimeError("a deleted id was returned")
        parts = {"recall": slice(None), "recall_lost": self.lost, "recall_kept": ~self.lost}
        found = {name: recall_at_k(ids[rows], self.truth[rows], K) if len(ids[rows]) else None
                 for name, rows in parts.items()}  # fmt: skip
        return found | {"unreachable": unreachable(index)}

    def rebuilt(self, name, **settings):
        index = INDEXES[name](DIM, **settings)
        index.build(self.live, dataset("clustered", self.n).vectors[self.live])
        return index


def unreachable(index):
    """Live nodes that following links on layer 0 from the entry point never gets to.

    LayeredGraph.reachable does the same node by node; this goes one whole step at a time.
    """
    if not isinstance(index, HNSWIndex):
        return None
    graph = index.graph
    links, seen = graph.arrays().links0, np.zeros(len(graph), dtype=bool)
    edge = np.array([graph.entry_point])
    while len(edge):
        seen[edge] = True
        nearby = links[edge]
        nearby = nearby[nearby >= 0]
        edge = np.unique(nearby[~seen[nearby]])
    return int((~seen[graph.nodes_on(0)]).sum())


# --- measuring --------------------------------------------------------------------------------------


def timed(call, *args, **options):
    start = time.perf_counter()
    call(*args, **options)
    return 1e3 * (time.perf_counter() - start)


def measure_deletes(name, n, cases, again):
    """Rows for one index and N: every case after the delete, after compact(), and built again."""
    queries = dataset("clustered", n).queries[: N_TIMED[name]]
    base, rows = INDEXES[name](DIM), []
    build_index(base, dataset("clustered", n))
    for case in cases:
        if name == "flat" and case.kind == "clusters":
            continue  # brute force does not care which rows are dead
        index = copy.deepcopy(base)
        ms = {"delete_ms": timed(index.delete, case.dead, auto_compact=False), "compact_ms": None}
        states = [("deleted", index)]
        for state, current in states:
            if state == "compacted":
                ms["compact_ms"] = timed(current.compact)
            elif state == "rebuilt":
                ms = dict.fromkeys(ms)
            rows.append({"index": name, "n": n, "kind": case.kind, "share": case.share,
                         "state": state, **case.quality(current),
                         **latency_stats(time_queries(current, queries, K)),
                         "memory_mb": current.nbytes / 1e6, **ms})  # fmt: skip
            if state == "deleted" and case.share:
                states.append(("compacted", index))
                if name != "flat":
                    # Copied, because arrays that come from another process are not in large
                    # memory pages as NumPy's own are: the same index was ~7% slower.
                    states.append(("rebuilt", copy.deepcopy(again[name, n, case.kind, case.share])))
        line_ = "  ".join(f"{r['state']} {r['recall']:.4f} {r['mean_ms']:.3f} ms"
                          for r in rows if (r["kind"], r["share"]) == (case.kind, case.share))
        print(f"  {name:4} {n:>7,} {case.kind:8} {case.share:4.0%}: {line_}", flush=True)
    return rows


def rebuild(job):
    name, case = job
    return (name, case.n, case.kind, case.share), case.rebuilt(name)


def link_back(job):
    """One seed: the same graph repaired in two ways, and built again. No clock: runs crowded."""
    seed, cases = job
    base, rows = HNSWIndex(DIM, seed=seed), []
    build_index(base, dataset("clustered", cases[0].n))
    for case in cases:
        for how in ("no", "yes", "rebuilt"):
            if how == "rebuilt":
                index = case.rebuilt("hnsw", seed=seed) if case.share else base
            else:
                index = copy.deepcopy(base)
                index.delete(case.dead, auto_compact=False, link_back=how == "yes")
            rows.append({"seed": seed, "n": case.n, "kind": case.kind, "share": case.share,
                         "link_back": how, **case.quality(index),
                         "links0": float(index.graph.degrees(0).mean())})  # fmt: skip
    return rows


def speeds(n):
    """Deletes of 1 to 10,000 ids, and inserts one by one and 1,000 at a time."""
    ds, rows = dataset("clustered", n), []
    more = dataset("random", 10_000).vectors if QUICK else dataset("clustered", n).vectors[:10_000]
    more = more[: n // 10] + 0.01  # near the stored vectors, but new
    for name in INDEXES:
        base = INDEXES[name](DIM)
        build_index(base, ds)
        for count in (1, 10, 100, 1_000, 10_000):
            if count <= n // 10:
                dead = np.random.default_rng(SEED + 2).permutation(n)[:count]
                runs = [timed(copy.deepcopy(base).delete, dead, auto_compact=False)
                        for _ in range(5 if count < 1_000 else 3)]  # fmt: skip
                rows.append({"index": name, "n": n, "what": "delete", "count": count,
                             "ms": float(np.median(runs))})  # fmt: skip
        # A built index has no spare room: the first add moves everything once. Not counted here.
        base.add([n], more[:1])
        ids = np.arange(n + 1, n + 1 + len(more))
        parts = np.array_split(ids, max(1, len(ids) // 1_000))
        ms = sum(timed(base.add, part, more[part - n - 1]) for part in parts)
        rows.append({"index": name, "n": n, "what": "insert", "count": len(parts[0]),
                     "ms": ms / len(parts)})  # fmt: skip
        ids = np.arange(2 * n, 2 * n + 200)
        ms = sum(timed(base.add, [i], more[i - 2 * n][None] + 0.01) for i in ids.tolist())
        rows.append({"index": name, "n": n, "what": "insert", "count": 1, "ms": ms / len(ids)})
    return rows


def run():
    all_cores, fast = os.sched_getaffinity(0), performance_cores()
    warm = HNSWIndex(DIM)  # so that no measurement includes the compiler
    warm.build(np.arange(60), dataset("clustered", NS[0]).vectors[:60])
    warm.delete([1, 2])
    warm.search(np.zeros(DIM), K)
    cases = {n: [Case(n, kind, share) for kind in KINDS for share in SHARES
                 if share or kind == "random"] for n in NS}  # fmt: skip
    # Nothing here is timed, so it runs four at a time, on the fast cores.
    os.sched_setaffinity(0, set(fast))
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [(name, case) for n in NS for case in cases[n] if case.share
                for name in ("ivf", "hnsw")]  # fmt: skip
        again = dict(pool.map(rebuild, jobs))
        some = [c for c in cases[NS[-1]] if c.share in (0.0, 0.10, 0.40)]
        seeds = [row for rows in pool.map(link_back, [(s, some) for s in SEEDS]) for row in rows]
    print(f"Untimed part done after {time.perf_counter() - START:.0f} s", flush=True)
    os.sched_setaffinity(0, {fast[0]})  # from here on: one fast core, nothing else running
    rows = [r for n in NS for name in INDEXES
            for r in measure_deletes(name, n, cases[n], again)]  # fmt: skip
    speed = [r for n in NS for r in speeds(n)]
    os.sched_setaffinity(0, all_cores)
    return rows, seeds, speed


# --- tables and plot ----------------------------------------------------------------------------------


def report(rows, seeds, speed):
    def show(value, form):
        return "-" if value is None else format(value, form)

    for n in NS:
        print(f"\nN = {n:,}\n| index | deleted | share | state | recall@10 | cluster gone | cluster "
              "still there | unreachable | ms | p95 | memory, MB | delete, ms | compact, ms |")
        print("|---|---|---:|---|" + "---:|" * 9)
        for r in pick(rows, n=n):
            print(f"| {NAMES[r['index']]} | {r['kind']} | {r['share']:.0%} | {r['state']} | "
                  f"{r['recall']:.4f} | {show(r['recall_lost'], '.3f')} | "
                  f"{show(r['recall_kept'], '.4f')} | {show(r['unreachable'], '.0f')} | "
                  f"{r['mean_ms']:.3f} | {r['p95_ms']:.3f} | {r['memory_mb']:.1f} | "
                  f"{show(r['delete_ms'], '.1f')} | {show(r['compact_ms'], '.1f')} |")
    print(f"\nLinking back, N = {NS[-1]:,}, HNSW: recall@10 (unreachable live nodes)")
    print("| deleted | share | seed | not linking back | linking back | built again | links per node: "
          "no | yes | again |\n|---|---:|---:|" + "---:|" * 6)
    for kind in KINDS:
        for share in (0.0, 0.10, 0.40):
            for seed in SEEDS:
                three = [pick(seeds, kind=kind, share=share, seed=seed, link_back=how)
                         for how in ("no", "yes", "rebuilt")]  # fmt: skip
                if three[0]:
                    print(f"| {kind} | {share:.0%} | {seed} | " + " | ".join(
                        f"{r['recall']:.4f} ({r['unreachable']:.0f})" for (r,) in three) + " | "
                        + " | ".join(f"{r['links0']:.1f}" for (r,) in three) + " |")  # fmt: skip
    print("\n| index | N | what | at a time | ms per call | vectors per s |\n|---|---:|---|---:|---:|---:|")
    for r in speed:
        print(f"| {NAMES[r['index']]} | {r['n']:,} | {r['what']} | {r['count']:,} | {r['ms']:.3f} | "
              f"{1e3 * r['count'] / r['ms']:,.0f} |")


def plot(rows, seeds, n, path, machine):
    """Top: HNSW's recall against a rebuild. Bottom: query time before and after compact()."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharex=True)
    looks = {"deleted": line("#257de0", "o", "after delete()"),
             "compacted": line("#00b894", "^", "after compact()"),
             "rebuilt": line("#f47230", "s", "built again")}  # fmt: skip
    data = pick(rows, n=n)
    for ax, kind in zip(axes[0], KINDS, strict=True):
        whole = pick(data, index="hnsw", kind="random", share=0.0, state="deleted")
        for state in ("rebuilt", "deleted"):
            mine = whole + [r for r in pick(data, index="hnsw", kind=kind, state=state)
                            if r["share"]]  # fmt: skip
            ax.plot([100 * r["share"] for r in mine], [r["recall"] for r in mine], **looks[state])
        ax.set_title(f"HNSW, {'random vectors' if kind == 'random' else 'whole clusters'} deleted",
                     fontsize=10, color=TEXT)  # fmt: skip
        ax.set_ylabel("recall@10 on the vectors that are left", color=TEXT)
    for ax, name in zip(axes[1], ("flat", "hnsw"), strict=True):
        whole = pick(data, index=name, kind="random", share=0.0, state="deleted")
        for state in ("deleted", "compacted"):
            mine = whole + [r for r in pick(data, index=name, kind="random", state=state)
                            if r["share"]]  # fmt: skip
            ax.plot([100 * r["share"] for r in mine], [r["mean_ms"] for r in mine], **looks[state])
        ax.set_ylim(bottom=0)
        ax.set_title(f"{NAMES[name]}, random vectors deleted", fontsize=10, color=TEXT)
        ax.set_ylabel("ms per query, one at a time", color=TEXT)
        ax.set_xlabel("% of the vectors deleted", color=TEXT)
    finish(fig, axes, f"Deleting vectors (clustered data, N = {n:,})",
           f"Every point is one delete from the full index. compact() leaves HNSW's recall as it is. "
           f"The y-axes differ. D = {DIM}, k = {K}, {N_QUERIES} queries,\none seed ({SEED}), 1 thread. "
           f"Machine: {machine}", path)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / f"{name}.csv" for name in ("delete", "delete_link_back", "delete_speed")]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        for found, file in zip(run(), files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - START:.0f} s")
    rows, seeds, speed = (load_csv(file) for file in files)  # report what was saved
    report(rows, seeds, speed)
    plot(rows, seeds, NS[-1], plots / "delete.png", machine)
    print(f"\nWrote {', '.join(f.name for f in files)} in {results} and delete.png in {plots}")


START = time.perf_counter()
if __name__ == "__main__":
    main()
