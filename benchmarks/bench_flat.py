"""Bench (step 9, run through the step 11 harness): the brute-force baseline (FlatIndex).

Question: how fast is exact search as N and D grow, for each metric, and how much does
answering a batch of queries in one matrix multiply help over one query at a time?
Every approximate index's speedup will be measured against these numbers.

Run from the repository root:   python benchmarks/bench_flat.py
Writes benchmarks/results/flat.csv and benchmarks/plots/flat_qps.png.
"""

import os

# Pin BLAS to ONE thread before NumPy loads (it reads these once, at import). Fair against
# single-threaded indexes and reproducible; thread scaling is its own experiment (step 23).
# Override for a one-off run:  OPENBLAS_NUM_THREADS=4 python benchmarks/bench_flat.py
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.datasets import make_random
from vectorforge.evaluation import add_speedup, evaluate, machine_info, save_csv
from vectorforge.indexes.flat import FlatIndex

NS = [1_000, 10_000, 100_000]
DS = [32, 128, 384]
METRICS = ["l2", "cosine", "dot"]
N_QUERIES = 100
K = 10
BATCH_REPEATS = 20  # 5 gave one 2x outlier on this laptop; 20 averages out the noise
SEED = 0


def run():
    rows = []
    for d in DS:
        for n in NS:
            for metric in METRICS:
                ds = make_random(n, d, n_queries=N_QUERIES, metric=metric, seed=SEED)
                row = evaluate("flat", FlatIndex(d, metric), ds, k=K,
                               cache_dir=CACHE_DIR, batch_repeats=BATCH_REPEATS)
                rows.append(row)
                print(f"  N={n:>7,} D={d:>3} {metric:>6}: {row['mean_ms']:.3f} ms/query, "
                      f"recall@10 {row['recall@10']:.3f}", flush=True)
    return add_speedup(rows)


def plot(rows, path, machine):
    colors = {"l2": "tab:blue", "cosine": "tab:orange", "dot": "tab:green"}
    fig, axes = plt.subplots(1, len(DS), figsize=(14, 4.4), sharey=True)
    for ax, d in zip(axes, DS, strict=True):
        for metric in METRICS:
            mine = [r for r in rows if r["dim"] == d and r["metric"] == metric]
            for column, style, mode in (("batch_qps", "-o", "batch"), ("qps", "--s", "single")):
                ax.plot(NS, [r[column] for r in mine], style, color=colors[metric],
                        label=f"{metric}, {mode}")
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

    print(f"\n{'N':>8} {'D':>4} {'metric':>7} | {'single ms':>9} {'p95':>7} {'QPS':>8} | "
          f"{'batch QPS':>9} | {'batch gain':>10} | {'recall@10':>9} | {'build s':>7} {'MB':>6}")
    for d in DS:
        for n in NS:
            for r in (r for r in rows if r["n"] == n and r["dim"] == d):
                print(f"{n:>8,} {d:>4} {r['metric']:>7} | {r['mean_ms']:>9.4f} "
                      f"{r['p95_ms']:>7.3f} {r['qps']:>8,.0f} | {r['batch_qps']:>9,.0f} | "
                      f"{r['batch_qps'] / r['qps']:>9.1f}x | {r['recall@10']:>9.3f} | "
                      f"{r['build_s']:>7.3f} {r['memory_mb']:>6.1f}")
    print("\nWrote benchmarks/results/flat.csv and benchmarks/plots/flat_qps.png")


if __name__ == "__main__":
    main()
