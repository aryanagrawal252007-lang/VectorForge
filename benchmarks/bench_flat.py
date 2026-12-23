"""Bench (step 9): the brute-force baseline (FlatIndex).

Question: how fast is exact search as N and D grow, for each metric, and how much does
answering a batch of queries in one matrix multiply help over one query at a time?
Every approximate index's speedup will be measured against these numbers.

Run from the repository root:   python benchmarks/bench_flat.py
Writes benchmarks/results/flat.csv and benchmarks/plots/flat_qps.png.
"""

import os
import time

# Pin BLAS to ONE thread before NumPy loads (it reads these once, at import). Fair against
# single-threaded indexes and reproducible; thread scaling is its own experiment (step 23).
# Override for a one-off run:  OPENBLAS_NUM_THREADS=4 python benchmarks/bench_flat.py
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from common import PLOTS_DIR, RESULTS_DIR, machine_info, save_csv, time_ms

from vectorforge.indexes.flat import FlatIndex

NS = [1_000, 10_000, 100_000]
DS = [32, 128, 384]
METRICS = ["l2", "cosine", "dot"]
N_QUERIES = 100
K = 10
BATCH_REPEATS = 20  # 5 gave one 2x outlier on this laptop; 20 averages out the noise
SEED = 0


def single_query_times(index, queries):
    """Time each query on its own (one search call each): per-query latency in ms."""
    index.search(queries[0], K)  # warm-up
    times = []
    for q in queries:
        start = time.perf_counter()
        index.search(q, K)
        times.append((time.perf_counter() - start) * 1e3)
    return times


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    for d in DS:
        queries = rng.standard_normal((N_QUERIES, d), dtype=np.float32)
        for n in NS:
            X = rng.standard_normal((n, d), dtype=np.float32)
            for metric in METRICS:
                index = FlatIndex(d, metric)
                start = time.perf_counter()
                index.build(np.arange(n), X)
                build_s = time.perf_counter() - start
                memory_mb = n * (4 * d + 12) / 1e6  # vectors + id + ||x||^2 (dict not counted)

                single = single_query_times(index, queries)
                # Batch: one call for all queries; per-query time = call time / N_QUERIES.
                batch = [t / N_QUERIES for t in
                         time_ms(index.search_batch, queries, K, repeats=BATCH_REPEATS)]
                for mode, times in (("single", single), ("batch", batch)):
                    mean_ms = float(np.mean(times))
                    rows.append({
                        "n": n, "d": d, "metric": metric, "mode": mode, "k": K,
                        "queries": N_QUERIES, "mean_ms": round(mean_ms, 5),
                        "p95_ms": round(float(np.percentile(times, 95)), 5),
                        "qps": round(1e3 / mean_ms, 1), "build_s": round(build_s, 4),
                        "memory_mb": round(memory_mb, 2),
                    })
    return rows


def plot(rows, path, machine):
    colors = {"l2": "tab:blue", "cosine": "tab:orange", "dot": "tab:green"}
    fig, axes = plt.subplots(1, len(DS), figsize=(14, 4.4), sharey=True)
    for ax, d in zip(axes, DS, strict=True):
        for metric in METRICS:
            for mode, style in (("batch", "-o"), ("single", "--s")):
                qps = [r["qps"] for r in rows
                       if r["d"] == d and r["metric"] == metric and r["mode"] == mode]
                ax.plot(NS, qps, style, color=colors[metric], label=f"{metric}, {mode}")
        ax.set(xscale="log", yscale="log", title=f"D = {d}", xlabel="N (vectors stored)")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("queries per second (QPS)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Brute-force search (FlatIndex), k = {K}: batched (solid) vs one query at a "
                 f"time (dashed)")
    fig.text(0.5, 0.005, f"Gaussian random float32 vectors, seed {SEED}, {N_QUERIES} queries. "
             f"Machine: {machine}", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    machine = machine_info()
    print(f"Machine: {machine}\n")
    rows = run()
    save_csv(rows, RESULTS_DIR / "flat.csv")
    plot(rows, PLOTS_DIR / "flat_qps.png", machine)

    by = {(r["n"], r["d"], r["metric"], r["mode"]): r for r in rows}
    print(f"{'N':>8} {'D':>4} {'metric':>7} | {'single ms':>9} {'p95':>7} {'QPS':>8} | "
          f"{'batch ms/q':>10} {'QPS':>9} | {'batch gain':>10} | {'build s':>7} {'MB':>6}")
    for d in DS:
        for n in NS:
            for metric in METRICS:
                s, b = by[(n, d, metric, "single")], by[(n, d, metric, "batch")]
                print(f"{n:>8,} {d:>4} {metric:>7} | {s['mean_ms']:>9.4f} {s['p95_ms']:>7.3f} "
                      f"{s['qps']:>8,.0f} | {b['mean_ms']:>10.4f} {b['qps']:>9,.0f} | "
                      f"{b['qps'] / s['qps']:>9.1f}x | {s['build_s']:>7.3f} {s['memory_mb']:>6.1f}")
    print("\nWrote benchmarks/results/flat.csv and benchmarks/plots/flat_qps.png")


if __name__ == "__main__":
    main()
