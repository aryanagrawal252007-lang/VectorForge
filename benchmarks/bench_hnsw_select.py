"""Bench (step 17): HNSW neighbour selection, the heuristic against the M nearest ("simple").

Question: on clustered data, does the heuristic's choice of links (one per direction) give a
higher recall@10 than the M nearest at the same ef_search, and why?

For each dataset and each selection rule: one build (M = 16, ef_construction = 100, seed 0),
then
  - the graph: build time, memory, mean layer-0 degree, and how many nodes a BFS from the
    entry point reaches on each layer. A node it cannot reach can never be returned; for the
    missed ones, how many have no in-links at all, and what share of the queries' true
    neighbours they are.
  - recall@10 and time per query at ef_search 10, 20, 40, 80, 160: one timed search_batch
    pass of the 1,000 queries each (HNSW searches them one at a time anyway).
Brute force's time per query is printed for context only: speed is steps 18 and 19.

Data: clustered 1K and 10K (100 clusters: the case the heuristic is for) and random 10K as a
control, 128-D, seed 0, the same 1,000 queries as E3-E5 (ground truth from the cache).

Run from the repository root:   python benchmarks/bench_hnsw_select.py   (about 2 min)
Redraw the plot and tables from the saved CSVs, without measuring:   ... --replot
Explain the results, untimed (why nodes are missed, where searches start):  ... --investigate
(under 1 min: six 10K graphs in parallel processes)
Which neighbours simple selection still loses on clustered data, and whether list length
explains its lead on random data, also untimed:  ... --check-gaps   (about 1 min)
Writes benchmarks/results/hnsw_select.csv (one row per ef_search), hnsw_select_builds.csv
(one row per build), hnsw_select_causes.csv (--investigate), hnsw_select_lost.csv and
hnsw_select_lengths.csv (--check-gaps), and benchmarks/plots/hnsw_select.png.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_ivf_sweep import MUTED, TEXT, load_csv, plain_log_axis, style
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR
from matplotlib.ticker import FixedLocator, NullLocator

from vectorforge.datasets import gaussian_mixture, make_clustered, make_random
from vectorforge.evaluation import (
    GT_K,
    build_index,
    ground_truth,
    latency_stats,
    machine_info,
    recall_at_k,
    save_csv,
    time_queries,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import SELECTIONS, HNSWIndex, search_layer

DATASETS = [("clustered", 1_000), ("clustered", 10_000), ("random", 10_000)]
MAKERS = {"clustered": make_clustered, "random": make_random}
EF_SEARCHES = [10, 20, 40, 80, 160]
M, EF_CONSTRUCTION = 16, 100
DIM, N_QUERIES, SEED, K = 128, 1000, 0, 10

# First two slots of the validated categorical palette; marker shape is the second encoding.
STYLE = {"heuristic": ("#257de0", "o"), "simple": ("#f47230", "s")}

CURVE_CSV = RESULTS_DIR / "hnsw_select.csv"
BUILDS_CSV = RESULTS_DIR / "hnsw_select_builds.csv"
PLOT = PLOTS_DIR / "hnsw_select.png"

# --investigate: the Bench's two 10K datasets, plus 10 clusters of ~1,000 vectors, where a
# cluster is much larger than ef_construction. None = random data.
CAUSES_N = 10_000
CAUSES_CLUSTERS = [100, 10, None]
CAUSES_EFS = [10, 40, 160]
CAUSES_CSV = RESULTS_DIR / "hnsw_select_causes.csv"


def graph_stats(graph, true_top):
    """What a BFS from the entry point reaches, and who the nodes it misses are.

    true_top: (Q, K) true neighbours (rows). A node not reached on layer 0 can still be found
    by a search whose layer-0 walk starts elsewhere, so the share of true neighbours missed is
    a measure of the damage, not an exact ceiling on recall.
    """
    n = len(graph)
    reached = np.zeros(n, dtype=bool)
    reached[graph.reachable(0)] = True
    upper_missed = sum(
        len(graph.nodes_on(layer)) - len(graph.reachable(layer))
        for layer in range(1, graph.max_level + 1)
    )
    links = np.concatenate([graph.neighbors(node, 0) for node in range(n)])
    in_links = np.bincount(links, minlength=n)
    return {
        "layer_sizes": "/".join(str(s) for s in graph.layer_sizes().tolist()),
        "mean_degree0": float(graph.degrees(0).mean()),
        "unreachable0": int((~reached).sum()),
        "unreachable_upper": int(upper_missed),
        "no_in_links0": int(((in_links == 0) & ~reached).sum()),
        "true_nbrs_unreachable": float((~reached[true_top]).mean()),
    }


def run():
    curve, builds = [], []
    for kind, n in DATASETS:
        ds = MAKERS[kind](n, DIM, n_queries=N_QUERIES, seed=SEED)
        true_ids, _ = ground_truth(ds, GT_K, CACHE_DIR)
        flat = FlatIndex(DIM)
        build_index(flat, ds)
        flat_ms = latency_stats(time_queries(flat, ds.queries, K))["mean_ms"]
        print(f"{kind} {n:,}: brute force {flat_ms:.3f} ms per query", flush=True)
        for selection in SELECTIONS:
            # E6 measured the Python version, not the compiled one of step 19.
            index = HNSWIndex(DIM, m=M, ef_construction=EF_CONSTRUCTION, selection=selection,
                              seed=SEED, compiled=False)  # fmt: skip
            build_s = build_index(index, ds)
            stats = graph_stats(index.graph, true_ids[:, :K])
            builds.append({
                "data": kind, "n": n, "selection": selection, "m": M,
                "ef_construction": EF_CONSTRUCTION, "build_s": build_s,
                "ms_per_insert": 1e3 * build_s / n, "memory_mb": index.nbytes / 1e6, **stats,
            })  # fmt: skip
            print(f"  {selection:>9}: built in {build_s:.1f} s, layers {stats['layer_sizes']}, "
                  f"mean degree {stats['mean_degree0']:.1f}, unreachable on layer 0: "
                  f"{stats['unreachable0']}", flush=True)  # fmt: skip
            index.search_batch(ds.queries[:10], K)  # warm-up
            for ef in EF_SEARCHES:
                start = time.perf_counter()
                found, _ = index.search_batch(ds.queries, K, ef_search=ef)
                elapsed = time.perf_counter() - start
                curve.append({
                    "data": kind, "n": n, "selection": selection, "ef_search": ef,
                    "recall@10": recall_at_k(found, true_ids, K),
                    "mean_ms": 1e3 * elapsed / ds.n_queries, "flat_ms": flat_ms,
                })  # fmt: skip
                print(f"    ef_search {ef:>3}: recall@10 {curve[-1]['recall@10']:.3f}, "
                      f"{curve[-1]['mean_ms']:.3f} ms per query", flush=True)
    return curve, builds


# --- why: --investigate --------------------------------------------------------------------


class RecordingIndex(HNSWIndex):
    """An HNSWIndex that notes, for every insertion, what its layer-0 selection saw.

    _insert selects once per layer, layer 0 last, so the last note per node is layer 0's.
    """

    def __init__(self, *args, labels, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels = labels
        self.shrinking = False
        self.only_own_cluster = {}  # node -> were all candidates from its own cluster?
        self.filled = {}  # node -> did the list fill up before every candidate was looked at?

    def _link_back(self, e, node, layer):
        self.shrinking = True
        super()._link_back(e, node, layer)
        self.shrinking = False

    def _select(self, cand, cand_d, m):
        keep = super()._select(cand, cand_d, m)
        if not self.shrinking:
            node = len(self.graph) - 1
            self.filled[node] = len(keep) == m and int(keep[-1]) < len(cand) - 1
            if self.labels is not None:
                self.only_own_cluster[node] = bool((self.labels[cand] == self.labels[node]).all())
        return keep


def with_labels(n, clusters):
    """The dataset, and the cluster of every vector and query (None for random data).

    make_clustered does not return labels, so its generator is replayed; the assert makes
    sure the replay gives the very same vectors.
    """
    if clusters is None:
        return make_random(n, DIM, n_queries=N_QUERIES, seed=SEED), None, None
    ds = make_clustered(n, DIM, n_clusters=clusters, n_queries=N_QUERIES, seed=SEED)
    rng = np.random.default_rng(SEED)
    centres = rng.standard_normal((clusters, DIM), dtype=np.float32)
    vectors, labels = gaussian_mixture(n, centres, 0.5, rng)
    queries, query_labels = gaussian_mixture(N_QUERIES, centres, 0.5, rng)
    assert np.array_equal(vectors, ds.vectors) and np.array_equal(queries, ds.queries)
    return ds, labels, query_labels


def walk(index, query, ef):
    """One search, as HNSWIndex runs it: (start node on layer 0, rows found, distances computed)."""
    graph, inner, count = index.graph, index._distances_to(query), 0

    def distances(rows):
        nonlocal count
        count += len(rows)
        return inner(rows)

    ep = np.array([graph.entry_point])
    for layer in range(graph.max_level, 0, -1):
        ep = search_layer(graph, distances, ep, 1, layer)[0]
    rows, _ = search_layer(graph, distances, ep, ef, 0)
    return int(ep[0]), rows, count


def causes(case):
    """Build one graph and explain its misses: one row of hnsw_select_causes.csv."""
    clusters, selection = case
    ds, labels, query_labels = with_labels(CAUSES_N, clusters)
    index = RecordingIndex(DIM, m=M, ef_construction=EF_CONSTRUCTION, selection=selection,
                           seed=SEED, labels=labels)  # fmt: skip
    build_index(index, ds)
    graph = index.graph
    late = range(CAUSES_N // 2, CAUSES_N)  # insertions once the clusters have filled up
    lists = [graph.neighbors(node, 0) for node in range(CAUSES_N)]
    links = np.concatenate(lists)
    in_links = np.bincount(links, minlength=CAUSES_N)
    reached = np.zeros(CAUSES_N, dtype=bool)
    reached[graph.reachable(0)] = True
    missed = np.flatnonzero(~reached)
    orphans = missed[in_links[missed] == 0]
    row = {
        "data": "random" if clusters is None else "clustered", "n": CAUSES_N,
        "clusters": clusters, "selection": selection,
        "missed0": len(missed), "no_in_links0": len(orphans),
        "orphan_out_links": float(graph.degrees(0)[orphans].mean()) if len(orphans) else None,
        "nodes1": len(graph.nodes_on(1)),
        "missed1": len(graph.nodes_on(1)) - len(graph.reachable(1)),
        "list_filled_first": float(np.mean([index.filled[v] for v in late])),
        "only_own_cluster": None, "cross_cluster_links0": None,
    }  # fmt: skip
    if labels is not None:
        source = np.repeat(np.arange(CAUSES_N), [len(nb) for nb in lists])
        row["only_own_cluster"] = float(np.mean([index.only_own_cluster[v] for v in late]))
        row["cross_cluster_links0"] = float((labels[links] != labels[source]).mean())

    # Can a missed vector be found by searching for that very vector? A walk that starts at a
    # reached node only ever sees reached nodes, so then no ef_search can find it.
    own = [walk(index, ds.vectors[v], max(CAUSES_EFS)) for v in missed]
    row["missed_found_by_own_vector"] = sum(int(v in r) for v, (_, r, _) in
                                            zip(missed, own, strict=True))  # fmt: skip
    row["missed_never_findable"] = sum(int(reached[start]) for start, _, _ in own)

    true_ids, _ = ground_truth(ds, GT_K, CACHE_DIR)
    for ef in CAUSES_EFS:
        walks = [walk(index, q, ef) for q in ds.queries]
        recall = np.array([recall_at_k(r[None, :], t[None, :], K)
                           for (_, r, _), t in zip(walks, true_ids, strict=True)])  # fmt: skip
        row[f"recall_ef{ef}"] = float(recall.mean())
        row[f"zero_recall_ef{ef}"] = int((recall == 0).sum())
        row[f"distances_ef{ef}"] = float(np.mean([c for _, _, c in walks]))
        if labels is None:
            row |= {"starts_elsewhere": None, f"recall_own_start_ef{ef}": None,
                    f"recall_other_start_ef{ef}": None, f"wrong_cluster_ef{ef}": None}  # fmt: skip
            continue
        own_start = labels[[start for start, _, _ in walks]] == query_labels
        row["starts_elsewhere"] = int((~own_start).sum())
        row[f"recall_own_start_ef{ef}"] = float(recall[own_start].mean())
        row[f"recall_other_start_ef{ef}"] = float(recall[~own_start].mean())
        row[f"wrong_cluster_ef{ef}"] = int(
            (labels[[r[0] for _, r, _ in walks]] != query_labels).sum()
        )
    return row


def investigate():
    cases = [(clusters, selection) for clusters in CAUSES_CLUSTERS for selection in SELECTIONS]
    with ProcessPoolExecutor(max_workers=len(cases)) as pool:  # nothing here is timed
        rows = list(pool.map(causes, cases))
    save_csv(rows, CAUSES_CSV)
    for r in rows:
        name = r["data"] if r["clusters"] is None else f"{r['clusters']} clusters"
        print(f"\n{name}, N = {r['n']:,}, {r['selection']}")
        for key, value in r.items():
            if key not in ("data", "n", "clusters", "selection") and value is not None:
                print(f"  {key:>28}: {value:,.3f}" if isinstance(value, float)
                      else f"  {key:>28}: {value:,}")  # fmt: skip
    print(f"\nWrote {CAUSES_CSV.name}")


# --- what is left: --check-gaps ------------------------------------------------------------

LOST_CSV = RESULTS_DIR / "hnsw_select_lost.csv"
LENGTHS_CSV = RESULTS_DIR / "hnsw_select_lengths.csv"


def build_plain(case):
    kind, n, selection, m = case
    ds = MAKERS[kind](n, DIM, n_queries=N_QUERIES, seed=SEED)
    index = HNSWIndex(DIM, m=m, ef_construction=EF_CONSTRUCTION, selection=selection, seed=SEED,
                      compiled=False)  # fmt: skip
    build_index(index, ds)
    return index


def lost_neighbours(job):
    """Which true neighbours a simple-selection graph loses at one ef_search, and whether they
    are nodes the entry point cannot reach."""
    index, n, ef = job
    ds = make_clustered(n, DIM, n_queries=N_QUERIES, seed=SEED)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    reached = np.zeros(n, dtype=bool)
    reached[index.graph.reachable(0)] = True
    found = index.search_batch(ds.queries, K, ef_search=ef)[0]
    lost = ~(true[:, :, None] == found[:, None, :]).any(axis=2)
    nodes = np.unique(true[lost])
    return {
        "n": n, "ef_search": ef, "recall@10": recall_at_k(found, true, K),
        "lost": int(lost.sum()), "lost_unreachable": int((lost & ~reached[true]).sum()),
        "lost_nodes": len(nodes), "which": " ".join(map(str, nodes)) if len(nodes) < 5 else "",
        "queries_all_true_unreachable": int((~reached[true]).all(axis=1).sum()),
    }  # fmt: skip


def with_equal_lengths(index, ds, lists, other):
    """Give every node of `index` a layer-0 list as long as its list in `other`.

    Too long: keep the nearest. Too short: add the nearest nodes from the other list.
    """
    for node in range(ds.n):
        mine, theirs = lists[node], other[node]
        pool = np.setdiff1d(theirs, mine) if len(mine) < len(theirs) else mine
        d = ((ds.vectors[pool] - ds.vectors[node]) ** 2).sum(axis=1)
        pool = pool[np.lexsort((pool, d))]
        if len(mine) < len(theirs):
            new = np.concatenate([mine, pool[: len(theirs) - len(mine)]])
        else:
            new = pool[: len(theirs)]
        index.graph.set_neighbors(node, 0, new)


def length_variant(job):
    """Recall on random data of one graph, optionally with its list lengths made equal."""
    name, index, other = job
    ds = make_random(CAUSES_N, DIM, n_queries=N_QUERIES, seed=SEED)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    if other is not None:
        lists, others = ([ix.graph.neighbors(v, 0).copy() for v in range(ds.n)]
                         for ix in (index, other))  # fmt: skip
        with_equal_lengths(index, ds, lists, others)
    degree = index.graph.degrees(0)
    flat = FlatIndex(DIM)
    build_index(flat, ds)
    nearest = flat.search_batch(ds.vectors, K + 1)[0][:, 1:]  # each node's own true K nearest
    linked = np.mean([np.isin(nearest[v], index.graph.neighbors(v, 0)).mean()
                      for v in range(ds.n)])  # fmt: skip
    row = {"graph": name, "mean_degree0": float(degree.mean()),
           "median_degree0": float(np.median(degree)),
           "links_to_true_10nn": float(linked)}  # fmt: skip
    for ef in EF_SEARCHES:
        walks = [walk(index, q, ef) for q in ds.queries]
        row[f"recall_ef{ef}"] = recall_at_k(np.array([r[:K] for _, r, _ in walks]), true, K)
        row[f"distances_ef{ef}"] = float(np.mean([c for _, _, c in walks]))
    return row


def check_gaps():
    n = CAUSES_N
    cases = [("clustered", 1_000, "simple", M), ("clustered", n, "simple", M),
             ("random", n, "heuristic", M), ("random", n, "simple", M),
             ("random", n, "heuristic", 20), ("random", n, "simple", 14)]  # fmt: skip
    with ProcessPoolExecutor(max_workers=6) as pool:  # nothing here is timed
        small, clustered, heur, simple, heur20, simple14 = pool.map(build_plain, cases)
        lost = pool.map(lost_neighbours, [(clustered, n, ef) for ef in (640, 320, 160)]
                        + [(small, 1_000, ef) for ef in (40, 80, 160, 1_000)])  # fmt: skip
        lengths = pool.map(length_variant, [
            (f"heuristic, M = {M}", heur, None),
            (f"simple, M = {M}", simple, None),
            ("simple, each list cut to the heuristic's length", simple, heur),
            ("heuristic, each list padded to simple's length", heur, simple),
            ("simple, M = 14", simple14, None),
            ("heuristic, M = 20", heur20, None),
        ])  # fmt: skip
        lost, lengths = sorted(lost, key=lambda r: (r["n"], r["ef_search"])), list(lengths)
    save_csv(lost, LOST_CSV)
    save_csv(lengths, LENGTHS_CSV)
    print("Clustered data, simple selection: true neighbours lost, of "
          f"{N_QUERIES * K:,}, and how many of those are unreachable nodes")
    for r in lost:
        print(f"  N = {r['n']:>6,}, ef_search {r['ef_search']:>5}: recall@10 {r['recall@10']:.4f}, "
              f"lost {r['lost']:>3}, unreachable {r['lost_unreachable']:>2}, distinct nodes "
              f"{r['lost_nodes']:>3} {r['which']}; queries with every true neighbour unreachable: "
              f"{r['queries_all_true_unreachable']}")  # fmt: skip
    print(f"\nRandom {n:,}: recall@10 / distances per query at ef_search "
          f"{', '.join(map(str, EF_SEARCHES))}")
    for r in lengths:
        cells = "  ".join(f"{r[f'recall_ef{ef}']:.3f}/{r[f'distances_ef{ef}']:<5,.0f}"
                          for ef in EF_SEARCHES)  # fmt: skip
        print(f"  {r['graph']:<48} degree {r['mean_degree0']:4.1f} (median "
              f"{r['median_degree0']:.0f}), links to true 10-NN {r['links_to_true_10nn']:.3f}: "
              f"{cells}")  # fmt: skip
    print(f"\nWrote {LOST_CSV.name} and {LENGTHS_CSV.name}")


# --- tables and plot -----------------------------------------------------------------------


def report(curve, builds):
    print(f"\n{'data':>9} {'N':>6} {'selection':>9} | {'build s':>7} {'ms/ins':>6} | "
          f"{'layer sizes':>16} {'degree':>6} | {'unreached':>9} {'upper':>5} {'no in':>5} "
          f"{'true nbrs':>9} | {'MB':>5}")  # fmt: skip
    for b in builds:
        print(f"{b['data']:>9} {b['n']:>6,} {b['selection']:>9} | {b['build_s']:>7.1f} "
              f"{b['ms_per_insert']:>6.2f} | {b['layer_sizes']:>16} {b['mean_degree0']:>6.1f} | "
              f"{b['unreachable0']:>9} {b['unreachable_upper']:>5} {b['no_in_links0']:>5} "
              f"{100 * b['true_nbrs_unreachable']:>8.2f}% | {b['memory_mb']:>5.1f}")  # fmt: skip
    for kind, n in DATASETS:
        mine = [r for r in curve if (r["data"], r["n"]) == (kind, n)]
        print(f"\n{kind}, N = {n:,} (brute force {mine[0]['flat_ms']:.3f} ms per query)")
        print(f"  {'ef_search':>9} | {'heuristic R@10':>14} {'ms':>6} | {'simple R@10':>11} "
              f"{'ms':>6} | {'gap':>6}")
        for ef in EF_SEARCHES:
            h, s = (next(r for r in mine if (r["selection"], r["ef_search"]) == (sel, ef))
                    for sel in ("heuristic", "simple"))  # fmt: skip
            print(f"  {ef:>9} | {h['recall@10']:>14.3f} {h['mean_ms']:>6.3f} | "
                  f"{s['recall@10']:>11.3f} {s['mean_ms']:>6.3f} | "
                  f"{h['recall@10'] - s['recall@10']:>+6.3f}")


def plot(curve, path, machine):
    """Top: recall@10 against ef_search. Bottom: recall@10 against time per query."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(14, 8.4))
    for j, (kind, n) in enumerate(DATASETS):
        top, bottom = axes[0, j], axes[1, j]
        flat_ms = next(r["flat_ms"] for r in curve if (r["data"], r["n"]) == (kind, n))
        bottom.axvline(flat_ms, color=MUTED, linestyle="--", linewidth=1.2, label="brute force")
        for selection in SELECTIONS:
            color, marker = STYLE[selection]
            mine = sorted((r for r in curve
                           if (r["data"], r["n"], r["selection"]) == (kind, n, selection)),
                          key=lambda r: r["ef_search"])  # fmt: skip
            recall = [r["recall@10"] for r in mine]
            line = {"color": color, "marker": marker, "linewidth": 1.6, "markersize": 6,
                    "markeredgecolor": "white", "markeredgewidth": 0.8, "label": selection}
            top.plot([r["ef_search"] for r in mine], recall, **line)
            bottom.plot([r["mean_ms"] for r in mine], recall, **line)
        top.set(xscale="log")
        top.xaxis.set_major_locator(FixedLocator(EF_SEARCHES))
        top.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        top.xaxis.set_minor_locator(NullLocator())
        bottom.set(xscale="log")
        plain_log_axis(bottom.xaxis, lambda v: f"{v:g}")
        top.set_title(f"{kind}, N = {n:,}", fontsize=10, color=TEXT)
        top.set_xlabel("ef_search (log)", color=TEXT)
        bottom.set_xlabel("ms per query, one at a time (log)", color=TEXT)
        for ax in (top, bottom):
            low, high = ax.get_ylim()
            ax.set_yticks([t for t in ax.get_yticks() if low <= t <= 1 + 1e-9])  # recall <= 1
            ax.set_ylim(low, high)
            style(ax)
        if j == 0:
            top.set_ylabel("recall@10", color=TEXT)
            bottom.set_ylabel("recall@10", color=TEXT)
    legend = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        legend |= dict(zip(labels, handles, strict=True))
    fig.legend(legend.values(), legend.keys(), loc="upper center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"HNSW neighbour selection: the heuristic against the M nearest "
                 f"(M = {M}, ef_construction = {EF_CONSTRUCTION}, k = {K})", color=TEXT)
    fig.text(0.5, 0.005, f"Bottom row: points are ef_search {', '.join(map(str, EF_SEARCHES))}, "
             f"left to right; left of the dashed line = faster than brute force. The y-axes differ "
             f"between columns.\nD = {DIM}, {N_QUERIES} queries, one seed ({SEED}). Machine: "
             f"{machine}", ha="center", fontsize=8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.045, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    if "--investigate" in sys.argv[1:]:
        investigate()
        return
    if "--check-gaps" in sys.argv[1:]:
        check_gaps()
        return
    machine = machine_info()
    if "--replot" in sys.argv[1:]:
        curve, builds = load_csv(CURVE_CSV), load_csv(BUILDS_CSV)
    else:
        print(f"Machine: {machine}\n")
        start = time.perf_counter()
        curve, builds = run()
        print(f"\nTotal {time.perf_counter() - start:.0f} s")
        save_csv(curve, CURVE_CSV)
        save_csv(builds, BUILDS_CSV)
    plot(curve, PLOT, machine)
    report(curve, builds)
    print(f"\nWrote {CURVE_CSV.name}, {BUILDS_CSV.name} and {PLOT.name}")


if __name__ == "__main__":
    main()
