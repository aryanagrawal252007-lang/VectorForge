"""Bench (step 11): the evaluation harness on random vs clustered data.

Questions:
  1. Through the harness, does brute force find every true neighbour (recall 1.0) at
     N up to 100K with 1,000 queries, on both kinds of data?
  2. How long does ground truth take to compute, and to load from the cache?
  3. How different are the two kinds of data? Per query, "relative contrast" = median
     distance to all stored vectors / distance to the nearest one. Near 1: every point is
     about as far as every other, nothing can be skipped. Large: clear structure, which IVF
     and HNSW exploit. Brute-force speed should not depend on it.

Run from the repository root:   python benchmarks/bench_harness.py
Writes benchmarks/results/harness.csv and benchmarks/plots/harness_datasets.png.
"""

import os

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time

import matplotlib.pyplot as plt
import numpy as np
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.datasets import make_clustered, make_random
from vectorforge.evaluation import (
    GT_K,
    evaluate,
    fingerprint,
    ground_truth,
    machine_info,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.metrics import squared_euclidean

NS = [1_000, 10_000, 100_000]
DIM = 128
N_QUERIES = 1000
CONTRAST_QUERIES = 200  # needs every query-to-vector distance, so use a subset
K = 10
SEED = 0
MAKERS = {"random": make_random, "clustered": make_clustered}
COLORS = {"random": "tab:gray", "clustered": "tab:purple"}


def relative_contrast(ds, n_queries):
    """Per query: median distance to all stored vectors / distance to the nearest one."""
    out = []
    for start in range(0, n_queries, 50):
        d = np.sqrt(squared_euclidean(ds.queries[start : start + 50], ds.vectors))
        out.append(np.median(d, axis=1) / d.min(axis=1))
    return np.concatenate(out)


def time_ground_truth(ds):
    """Seconds to compute (and save) the ground truth, then to load it from the cache."""
    (CACHE_DIR / f"gt-{fingerprint(ds, GT_K)}.npz").unlink(missing_ok=True)  # force cold
    start = time.perf_counter()
    ground_truth(ds, GT_K, CACHE_DIR)
    cold = time.perf_counter() - start
    start = time.perf_counter()
    ground_truth(ds, GT_K, CACHE_DIR)  # includes hashing the data for the cache key
    return cold, time.perf_counter() - start


def run():
    rows, contrasts = [], {}
    for kind, make in MAKERS.items():
        for n in NS:
            ds = make(n, DIM, n_queries=N_QUERIES, seed=SEED)
            cold, cached = time_ground_truth(ds)
            row = evaluate("flat", FlatIndex(DIM), ds, k=K, cache_dir=CACHE_DIR)
            contrast = relative_contrast(ds, CONTRAST_QUERIES)
            contrasts[kind, n] = contrast
            rows.append(row | {
                "data": kind, "gt_cold_s": cold, "gt_cached_s": cached,
                "contrast_median": float(np.median(contrast)),
            })  # fmt: skip
            print(f"  {kind:>9} N={n:>7,}: recall@10 {row['recall@10']:.3f}, ground truth "
                  f"{cold:.2f} s cold / {cached * 1e3:.1f} ms cached", flush=True)
    return rows, contrasts


def plot(rows, contrasts, path, machine):
    fig, (ax_c, ax_l, ax_g) = plt.subplots(1, 3, figsize=(15, 4.4))

    big = NS[-1]
    bins = np.linspace(1, max(c.max() for c in contrasts.values()), 40)
    for kind in MAKERS:
        ax_c.hist(contrasts[kind, big], bins=bins, alpha=0.7, color=COLORS[kind], label=kind)
    ax_c.set(title=f"How much closer is the nearest neighbour? (N = {big:,})",
             xlabel="median distance / nearest distance (per query)", ylabel="queries")
    ax_c.legend()

    for kind in MAKERS:
        mine = [r for r in rows if r["data"] == kind]
        ax_l.plot(NS, [r["mean_ms"] for r in mine], "-o", color=COLORS[kind], label=kind)
        ax_g.plot(NS, [r["gt_cold_s"] for r in mine], "-o", color=COLORS[kind],
                  label=f"{kind}: compute + save")
        ax_g.plot(NS, [r["gt_cached_s"] for r in mine], "--s", color=COLORS[kind],
                  label=f"{kind}: load from cache")
    ax_l.set(title="Brute force does not care about structure", xscale="log", yscale="log",
             xlabel="N (vectors stored)", ylabel=f"mean latency per query, k = {K} (ms)")
    ax_g.set(title=f"Ground truth for {N_QUERIES:,} queries (top {GT_K})", xscale="log",
             yscale="log", xlabel="N (vectors stored)", ylabel="seconds")
    for ax in (ax_l, ax_g):
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    fig.text(0.5, 0.005, f"D = {DIM}, metric l2, seed {SEED}; clustered = 100 Gaussian "
             f"clusters, spread 0.5. Machine: {machine}", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    machine = machine_info()
    print(f"Machine: {machine}\n")
    rows, contrasts = run()
    save_csv(rows, RESULTS_DIR / "harness.csv")
    plot(rows, contrasts, PLOTS_DIR / "harness_datasets.png", machine)

    print(f"\n{'data':>9} {'N':>8} | {'R@1':>5} {'R@10':>5} {'R@100':>5} | {'mean ms':>7} "
          f"{'p95 ms':>7} | {'GT cold s':>9} {'cached ms':>9} | {'contrast':>8} | {'MB':>6}")
    for r in rows:
        print(f"{r['data']:>9} {r['n']:>8,} | {r['recall@1']:>5.3f} {r['recall@10']:>5.3f} "
              f"{r['recall@100']:>5.3f} | {r['mean_ms']:>7.3f} {r['p95_ms']:>7.3f} | "
              f"{r['gt_cold_s']:>9.2f} {r['gt_cached_s'] * 1e3:>9.1f} | "
              f"{r['contrast_median']:>8.2f} | {r['memory_mb']:>6.1f}")
    print("\nWrote benchmarks/results/harness.csv and benchmarks/plots/harness_datasets.png")


if __name__ == "__main__":
    main()
