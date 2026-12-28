"""Bench (step 22): searching only the vectors whose metadata fits a filter.

Questions:
  1. How do recall@10 and time change with the filter's selectivity (the share that passes), for
     filtering inside the HNSW walk, filtering its results afterwards, and brute force on what passes?
  2. Where do the walk and brute force take the same time, at 10K and at 100K?
  3. What if passing has to do with the position: only some clusters pass, and the query's may not?
  4. What does making the filter cost (SQLite, then the mask), and a filter that is used only once?
  5. Which of walk and post-filtering is faster at the same recall? Both get the same knob: how many
     vectors that pass they collect (the walk's ef; what post-filtering fetches for) before the
     best k are returned. Largest N only.

Methods, all with one query at a time and the same true answers (an index of only what passes):
  walk         HNSW's filtered walk, never switching to brute force
  brute force  FlatIndex with a filter
  HNSW         HNSWIndex as it is, with its switch between those two
  post-filter  a normal HNSW search, whose results are filtered afterwards. Given every advantage:
               it is told the selectivity s and fetches max(ef_search, k / s) at first, then twice as
               many until k of them pass. It is compiled too, and keeps many results in heaps.
  IVF          IVFIndex with a filter

Clustered data (100 clusters), D = 128, seed 0, k = 10, 300 queries, default settings (ef_search 50,
nprobe 8). Random filters: a random rank in the metadata, and {"rank": {"lt": s x N}}.

Run from the repository root:   python benchmarks/bench_filter.py   (about 100 s)
Only question 4 again, keeping the other CSVs: ... --cost (about 45 s).
Test the script on 2K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/filter.csv, filter_cost.csv, filter_tradeoff.csv and
benchmarks/plots/filter.png.
"""

import heapq
import math
import os
import sys
import time

# Same BLAS rule as every bench: one thread, set before NumPy is imported (see EXPERIMENTS.md).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_delete import labels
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

from vectorforge.engine import VectorForge
from vectorforge.evaluation import (
    build_index,
    latency_stats,
    machine_info,
    recall_at_k,
    save_csv,
)
from vectorforge.indexes import hnsw
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.hnsw_fast import (
    _dot,
    _next_walk,
    _slot,
    distance_to,
    new_seen,
    walk_layer,
)
from vectorforge.indexes.ivf import IVFIndex

NS = [2_000] if QUICK else [10_000, 100_000]
MAIN = [1.0, 0.5, 0.1, 0.01, 0.001]  # every method
SWEEP = [1.0, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01, 0.001]  # walk, brute force
CLUSTERS = [50, 10, 1]  # so many of the 100 clusters pass
ASKED = 100 if QUICK else 300
COLLECT = [10, 20, 50, 100, 200]
TRADED = [("random", 0.5), ("random", 0.1), ("clusters", 0.5), ("clusters", 0.1)]
EF = 50
NAMES = {"walk": "filtered walk", "brute": "brute force on what passes", "hnsw": "HNSW, as it is",
         "post": "post-filtering", "ivf": "IVF"}  # fmt: skip


def predicted_switch(n):
    """Prediction 1, written before the code: 20 x ef / s distances against s x N."""
    return math.sqrt(20 * EF / n)


# --- post-filtering -------------------------------------------------------------------------------


@njit
def wide_walk(query, q_sq, space, graph, seen, entry, ef):
    """hnsw.search_layer, compiled with its two heaps. The library's walk_layer keeps its results
    in a sorted array, which is faster for the usual ef but far too slow for thousands."""
    walk = _next_walk(seen)
    seen.marks[entry] = walk
    d = distance_to(query, q_sq, space, entry)
    todo, best = [(d, np.int64(entry))], [(-d, -np.int64(entry))]
    while len(todo):
        d, c = heapq.heappop(todo)
        if len(best) == ef and (d, c) > (-best[0][0], -best[0][1]):
            break
        links, counts, row = _slot(graph, c, 0)
        for j in range(counts[row]):
            e = np.int64(links[row, j])
            if seen.marks[e] == walk:
                continue
            seen.marks[e] = walk
            d = distance_to(query, q_sq, space, e)
            if len(best) < ef:
                heapq.heappush(todo, (d, e))
                heapq.heappush(best, (-d, -e))
            elif (d, e) < (-best[0][0], -best[0][1]):
                heapq.heappush(todo, (d, e))
                heapq.heapreplace(best, (-d, -e))
    nodes = np.empty(len(best), dtype=np.int64)
    for i in range(len(best) - 1, -1, -1):  # the heap gives the farthest first
        nodes[i] = -heapq.heappop(best)[1]
    return nodes


@njit
def post_filter(space, graph, seen, query, entry_point, top, allowed, want, fetch):
    """(rows of the `want` nearest that pass, number of searches it took)."""
    q_sq = np.float64(_dot(query, query))
    entry = np.array([entry_point], dtype=np.int64)
    for layer in range(top, 0, -1):
        entry = walk_layer(query, q_sq, space, graph, seen, entry, 1, layer)[0]
    rounds = 0
    while True:
        rounds += 1
        if fetch <= 400:
            found = walk_layer(query, q_sq, space, graph, seen, entry, fetch, 0)[0]
        else:
            found = wide_walk(query, q_sq, space, graph, seen, entry[0], fetch)
        rows, n = np.full(want, -1, dtype=np.int64), 0
        for node in found:
            if n < want and allowed[node]:
                rows[n] = node
                n += 1
        if n == want or fetch >= len(allowed):
            return rows, rounds
        fetch *= 2


# --- filters and measuring -------------------------------------------------------------------------


class Case:
    """One filter: the ids that pass, the true answers, and which queries' own cluster passes."""

    def __init__(self, n, kind, share, ranks):
        self.n, self.kind, self.share = n, kind, share
        self.queries = dataset("clustered", n).queries[:ASKED]
        if kind == "random":
            self.passing = np.flatnonzero(ranks < round(share * n))
            self.own = None
        else:
            of_vectors, of_queries = labels(n)
            chosen = np.random.default_rng(SEED + 1).permutation(100)[: round(share * 100)]
            self.passing = np.flatnonzero(np.isin(of_vectors, chosen))
            self.own = np.isin(of_queries[:ASKED], chosen)
        exact = FlatIndex(DIM)
        exact.build(self.passing, dataset("clustered", n).vectors[self.passing])
        self.truth = exact.search_batch(self.queries, K)[0]

    def row(self, method, call, ids=lambda answer: answer):
        """Ask every query once: the same calls give the times and the answers to check.

        Never one query again and again: what it reads is then still in the processor's cache, and
        the filtered walk looks twice as fast as it is. `ids` turns an answer into K ids, untimed.
        """
        for query in self.queries[:5]:
            call(query)
        found, ms = [], []
        for query in self.queries:
            start = time.perf_counter()
            answer = call(query)
            ms.append(1e3 * (time.perf_counter() - start))
            found.append(ids(answer))
        found, ms = np.array(found), np.array(ms)
        want = min(K, len(self.passing))
        if not np.isin(found[found >= 0], self.passing).all():
            raise RuntimeError(f"{method} returned a vector that does not pass")
        row = {"n": self.n, "kind": self.kind, "share": self.share, "passing": len(self.passing),
               "method": method, "recall": recall_at_k(found[:, :want], self.truth[:, :want], want),
               "short": int(((found >= 0).sum(axis=1) < want).sum()), **latency_stats(ms),
               "median_ms": float(np.median(ms))}  # fmt: skip
        for name, part in (("own", self.own), ("other", None if self.own is None else ~self.own)):
            some = part is not None and part.any()
            row[f"recall_{name}"] = (
                recall_at_k(found[part, :want], self.truth[part, :want], want) if some else None
            )
            row[f"ms_{name}"] = float(ms[part].mean()) if some else None
        return row


def measure(case, indexes):
    """One row per method for one filter."""
    allowed = {name: index.allow(case.passing) for name, index in indexes.items()}
    graph_index, switch = indexes["hnsw"], hnsw._SCAN_SWITCH
    (space, graph), seen = graph_index._compiled_state(), new_seen(graph_index.graph.capacity)
    start = (graph_index.graph.entry_point, graph_index.graph.max_level)
    want, rounds = min(K, len(case.passing)), []

    def search(name):
        return lambda query: indexes[name].search(query, K, allowed=allowed[name])[0]

    def post(query):
        found, count = post_filter(
            space, graph, seen, query, *start, allowed["hnsw"].mask, want,
            max(EF, math.ceil(K / case.share)),
        )  # fmt: skip
        rounds.append(count)
        return np.concatenate([found, np.full(K - want, -1)])

    calls = {"walk": search("hnsw"), "brute": search("flat")}
    if case.kind == "clusters" or case.share in MAIN:
        calls |= {"hnsw": search("hnsw"), "post": post, "ivf": search("ivf")}
    rows = []
    for method, call in calls.items():
        hnsw._SCAN_SWITCH = 0 if method == "walk" else switch
        rows.append(case.row(method, call))
        rows[-1]["rounds"] = float(np.mean(rounds)) if method == "post" else None
    hnsw._SCAN_SWITCH = switch
    print(f"  {case.n:>7,} {case.kind:8} {case.share:6.1%}: " + "  ".join(
        f"{r['method']} {r['recall']:.3f} {r['mean_ms']:.3f} ms" for r in rows), flush=True)  # fmt: skip
    return rows


def tradeoff(case, index):
    """Walk and post-filtering, each collecting 10 to 200 vectors that pass."""
    allowed, switch = index.allow(case.passing), hnsw._SCAN_SWITCH
    (space, graph), seen = index._compiled_state(), new_seen(index.graph.capacity)
    start = (index.graph.entry_point, index.graph.max_level)

    def walk(ef):
        return lambda query: index.search(query, K, ef_search=ef, allowed=allowed)[0]

    def post(want):
        fetch = max(EF, math.ceil(want / case.share))
        return lambda query: post_filter(
            space, graph, seen, query, *start, allowed.mask, want, fetch
        )[0][:K]  # fmt: skip

    hnsw._SCAN_SWITCH = 0
    rows = [case.row(name, call(collect)) | {"collect": collect}
            for collect in COLLECT for name, call in (("walk", walk), ("post", post))]  # fmt: skip
    hnsw._SCAN_SWITCH = switch
    return rows


def without_filter(case, indexes):
    """The same searches without a filter, to compare with. `case` lets everything pass."""

    def search(name):
        return lambda query: indexes[name].search(query, K)[0]

    return [case.row(f"{name}, no filter", search(name)) | {"rounds": None} for name in ("hnsw", "ivf")]


def mean_ms(call, repeats=30):
    """(mean time, the last result) of something that does not depend on the query"""
    start = time.perf_counter()
    for _ in range(repeats):
        result = call()
    return 1e3 * (time.perf_counter() - start) / repeats, result


def cost(case, engine, indexes):
    """Making one filter, step by step, and whole searches with it: made anew each time, and kept.

    The searches are measured exactly like every other row (the same queries, once each, mean).
    index_ms is the search without the engine, to show what the engine adds.
    """
    where = {"rank": {"lt": round(case.share * case.n)}}
    sql_ms, passing = mean_ms(lambda: engine._metadata.ids_where(where))
    mask_ms, allowed = mean_ms(lambda: indexes["hnsw"].allow(passing))
    ivf_mask_ms, _ = mean_ms(lambda: indexes["ivf"].allow(passing))

    def kept(query):
        return engine.search(query, K, where=where)

    def new(query):
        engine._filters.clear()
        return engine.search(query, K, where=where)

    def ids(hits):
        return [hit.id for hit in hits] + [-1] * (K - len(hits))

    index = case.row("index", lambda query: indexes["hnsw"].search(query, K, allowed=allowed)[0])
    again, first = case.row("again", kept, ids), case.row("first", new, ids)
    if not index["recall"] == again["recall"] == first["recall"]:
        raise RuntimeError("the engine and its index found different neighbours")
    return {"n": case.n, "share": case.share, "passing": len(passing), "sql_ms": sql_ms,
            "mask_ms": mask_ms, "ivf_mask_ms": ivf_mask_ms, "first_ms": first["mean_ms"],
            "again_ms": again["mean_ms"], "index_ms": index["mean_ms"]}  # fmt: skip


def run(only_cost=False):
    rows, costs, traded, all_cores = [], [], [], os.sched_getaffinity(0)
    os.sched_setaffinity(0, {performance_cores()[0]})
    for n in NS:
        ranks = np.random.default_rng(SEED + 1).permutation(n)
        cases = [Case(n, "random", share, ranks) for share in SWEEP]
        cases += [Case(n, "clusters", count / 100, ranks) for count in CLUSTERS]
        indexes = {"flat": FlatIndex(DIM), "ivf": IVFIndex(DIM), "hnsw": HNSWIndex(DIM, ef_search=EF)}
        for index in indexes.values():
            build_index(index, dataset("clustered", n))
        print(f"N = {n:,}: built after {time.perf_counter() - START:.0f} s", flush=True)
        if not only_cost:
            rows += [row for case in cases for row in measure(case, indexes)]
            rows += without_filter(cases[0], indexes)
        engine = VectorForge(indexes["hnsw"])
        start = time.perf_counter()
        with engine._metadata.transaction():
            engine._metadata.add(np.arange(n), [{"rank": rank} for rank in ranks.tolist()])
        print(f"  {n:>7,} metadata with one key each: {time.perf_counter() - start:.2f} s to add, "
              f"{len(engine._metadata.to_bytes()) / 1e6:.1f} MB")  # fmt: skip
        costs += [cost(case, engine, indexes) for case in cases
                  if case.kind == "random" and case.share in MAIN]  # fmt: skip
        if n == NS[-1] and not only_cost:
            traded = [row for case in cases if (case.kind, case.share) in TRADED
                      for row in tradeoff(case, indexes["hnsw"])]  # fmt: skip
    os.sched_setaffinity(0, all_cores)
    return rows, costs, traded


# --- tables and plot ---------------------------------------------------------------------------------


def crossing(rows, n):
    """The selectivity where walk and brute force take equally long, from the measured mean times:
    on the straight line, in log-log scale, between the two filters around it."""
    times = {m: [r["mean_ms"] for r in pick(rows, n=n, kind="random", method=m)] for m in ("walk", "brute")}
    gap = np.log(times["walk"]) - np.log(times["brute"])  # below 0: the walk is faster
    shares = np.log([r["share"] for r in pick(rows, n=n, kind="random", method="walk")])
    last = int(np.flatnonzero(gap < 0).max())
    if last + 1 == len(gap):
        return None
    weight = gap[last] / (gap[last] - gap[last + 1])
    return float(np.exp(shares[last] + weight * (shares[last + 1] - shares[last])))


def report(rows, costs, traded):
    def show(value, form):
        return "-" if value is None else format(value, form)

    for n in NS:
        print(f"\nN = {n:,}, random filters: recall@10 and ms per query\n| pass | "
              + " | ".join(NAMES.values()) + " | searches per post-filtered query |")  # fmt: skip
        print("|---:|" + "---:|" * 6)
        for share in SWEEP:
            found = {r["method"]: r for r in pick(rows, n=n, kind="random", share=share)}
            print(f"| {share:.1%} | " + " | ".join(
                f"{found[m]['recall']:.4f} {found[m]['mean_ms']:.3f}" if m in found else "" for m in NAMES)
                + f" | {show(found['post']['rounds'], '.2f') if 'post' in found else ''} |")  # fmt: skip
        for r in rows:
            if r["n"] == n and "no filter" in r["method"]:
                print(f"{r['method']}: {r['recall']:.4f} {r['mean_ms']:.3f} ms")
        print(f"\nN = {n:,}, only some clusters pass\n| clusters | method | recall@10: own cluster passes | "
              "it does not | ms: passes | does not | p95 | short |\n|---:|---|" + "---:|" * 6)  # fmt: skip
        for r in pick(rows, n=n, kind="clusters"):
            print(f"| {100 * r['share']:.0f} | {NAMES[r['method']]} | {show(r['recall_own'], '.4f')} | "
                  f"{show(r['recall_other'], '.4f')} | {show(r['ms_own'], '.3f')} | "
                  f"{show(r['ms_other'], '.3f')} | {r['p95_ms']:.3f} | {r['short']} |")
        at, guess = crossing(rows, n), predicted_switch(n)
        if at:
            print(f"\nWalk = brute force at {at:.1%} (predicted {guess:.0%}): m^2 = {at**2 * n / EF:.1f} x ef x N."
                  f" The switch in use is at {math.sqrt(hnsw._SCAN_SWITCH * EF / n):.1%}.")  # fmt: skip
        print("not enough k results:", sum(r["short"] for r in pick(rows, n=n)))
    print("\n| N | pass | SQLite, ms | mask, ms | for IVF | first search with the filter | the next ones | "
          "the index alone |\n|---:|---:|" + "---:|" * 6)  # fmt: skip
    for r in costs:
        print(f"| {r['n']:,} | {r['share']:.1%} | {r['sql_ms']:.2f} | {r['mask_ms']:.2f} | "
              f"{r['ivf_mask_ms']:.2f} | {r['first_ms']:.2f} | {r['again_ms']:.3f} | {r['index_ms']:.3f} |")


    print(f"\nThe same knob for both, N = {NS[-1]:,}: recall@10 and ms (clusters: only queries whose own "
          "cluster does not pass)\n| filter | method | " + " | ".join(f"collects {c}" for c in COLLECT)
          + " |\n|---|---|" + "---:|" * len(COLLECT))  # fmt: skip
    for kind, share in TRADED:
        recall, ms = ("recall", "mean_ms") if kind == "random" else ("recall_other", "ms_other")
        for method in ("walk", "post"):
            mine = pick(traded, kind=kind, share=share, method=method)
            print(f"| {share:.0%} {kind} | {NAMES[method]} | "
                  + " | ".join(f"{r[recall]:.4f} {r[ms]:.3f}" for r in mine) + " |")  # fmt: skip


def plot(rows, costs, path, machine):
    looks = {"walk": line("#257de0", "o", "filtered walk"),
             "post": line("#f47230", "s", "post-filtering, fetching until it has k"),
             "brute": line("#00b894", "^", "brute force on what passes")}  # fmt: skip
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, n in zip(axes[0], (NS[0], NS[-1]), strict=True):
        for method, look in looks.items():
            mine = pick(rows, n=n, kind="random", method=method)
            ax.plot([100 * r["share"] for r in mine], [r["mean_ms"] for r in mine], **look)
        ax.axvline(100 * predicted_switch(n), color=MUTED, linestyle=":", linewidth=1.2,
                   label="predicted switch to brute force")  # fmt: skip
        if crossing(rows, n):
            ax.axvline(100 * crossing(rows, n), color=MUTED, linestyle="--", linewidth=1.2,
                       label="measured: equal times")  # fmt: skip
        ax.set(xscale="log", yscale="log")
        plain_log_axis(ax.yaxis, lambda v: f"{v:g}")
        ax.set_title(f"time, N = {n:,}", fontsize=10, color=TEXT)
        ax.set_ylabel("ms per query (log)", color=TEXT)
    recall, cost = axes[1]
    for method, look in looks.items():
        mine = pick(rows, n=NS[-1], kind="random", method=method)
        recall.plot([100 * r["share"] for r in mine], [r["recall"] for r in mine], **look)
    recall.set(xscale="log")
    recall.set_title(f"recall@10, N = {NS[-1]:,}", fontsize=10, color=TEXT)
    recall.set_ylabel("recall@10 among what passes", color=TEXT)
    mine = pick(costs, n=NS[-1])
    x = [100 * r["share"] for r in mine]
    cost.plot(x, [r["first_ms"] for r in mine], color=TEXT, marker="D", linewidth=1.6, markersize=5)
    cost.plot(x, [r["again_ms"] for r in mine], color=TEXT, marker="D", linewidth=1.6, markersize=5,
              markerfacecolor="white")  # fmt: skip
    cost.annotate("a new filter: SQLite + mask + search", (x[1], mine[1]["first_ms"]), (-8, -4),
                  textcoords="offset points", ha="right", va="bottom", fontsize=9, color=TEXT)  # fmt: skip
    cost.annotate("the same filter again: search only", (x[1], mine[1]["again_ms"]), (-8, -14),
                  textcoords="offset points", ha="right", va="top", fontsize=9, color=TEXT)  # fmt: skip
    cost.set(xscale="log", yscale="log")
    plain_log_axis(cost.yaxis, lambda v: f"{v:g}")
    cost.set_title(f"HNSW through the engine, N = {NS[-1]:,}", fontsize=10, color=TEXT)
    cost.set_ylabel("ms per query (log)", color=TEXT)
    for ax in axes.flat:
        ax.set_xticks([0.1, 1, 10, 100], ["0.1%", "1%", "10%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel("selectivity: vectors that pass the filter (log)", color=TEXT)
    finish(fig, axes, "Searching with a metadata filter (clustered data, random filters)",
           f"The y-axes differ. Post-filtering is told the selectivity. D = {DIM}, k = {K}, ef_search = {EF}, "
           f"{ASKED} queries, one seed ({SEED}), 1 thread.\nMachine: {machine}", path, columns=3)  # fmt: skip


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / f"{name}.csv" for name in ("filter", "filter_cost", "filter_tradeoff")]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        for found, file in zip(run("--cost" in sys.argv[1:]), files, strict=True):
            if found:  # --cost measures one of the three
                save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - START:.0f} s")
    rows, costs, traded = (load_csv(file) for file in files)  # report what was saved
    report(rows, costs, traded)
    plot(rows, costs, plots / "filter.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results} and filter.png in {plots}")


START = time.perf_counter()
if __name__ == "__main__":
    main()
