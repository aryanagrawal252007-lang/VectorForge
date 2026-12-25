"""Bench (step 12): k-means from scratch.

Questions:
  1. Seeding: with k = the true number of clusters, how do random, k-means++ and greedy
     k-means++ compare in final inertia, clusters found, iterations and time?
  2. Cost and quality vs k (16 ... 1024) on clustered and random data.
  3. Training on a sample: how much time does it save, and how much inertia (measured on
     all points) does it cost?

Run from the repository root:   python benchmarks/bench_kmeans.py   (about 2-3 minutes)
Writes benchmarks/results/kmeans.csv and benchmarks/plots/kmeans.png.
"""

import os

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time

import matplotlib.pyplot as plt
import numpy as np
from common import PLOTS_DIR, RESULTS_DIR

from vectorforge.datasets import gaussian_mixture, make_random
from vectorforge.evaluation import machine_info, save_csv
from vectorforge.indexes.kmeans import (
    INITS,
    assign,
    greedy_trials,
    kmeans,
    kmeans_plusplus,
    random_init,
)

N, DIM, TRUE_K, SPREAD, SEED = 100_000, 128, 100, 0.5, 0
IDEAL = N * SPREAD**2 * DIM  # inertia if every point sat with its own true centre
SEEDS = range(5)
KS = [16, 64, 256, 1024]
SAMPLE_K = 256
SAMPLE_SIZES = [10_000, 25_000, 50_000, N]
COLORS = {"random": "tab:gray", "k-means++": "tab:blue", "greedy-k-means++": "tab:red",
          "clustered": "tab:purple"}


def clustered_data():
    """make_clustered(N, DIM)'s recipe (same vectors), done here to keep the true centres."""
    rng = np.random.default_rng(SEED)
    centres = rng.standard_normal((TRUE_K, DIM), dtype=np.float32)
    X, _ = gaussian_mixture(N, centres, SPREAD, rng)
    return X, centres


def initial_centroids(X, k, init, seed):
    """Exactly the start kmeans(X, k, init=init, seed=seed) uses when it does not sample."""
    rng = np.random.default_rng(seed)
    if init == "random":
        return random_init(X, k, rng)
    trials = greedy_trials(k) if init == "greedy-k-means++" else 1
    return kmeans_plusplus(X, k, rng, n_trials=trials)


def row(experiment, data, init, k, sample, seed, seeding_s, total_s, result, ratio, ratio_vs,
        seeds_cover=None, found=None):
    return {
        "experiment": experiment, "data": data, "init": init, "k": k, "sample_size": sample,
        "seed": seed, "seeding_s": seeding_s, "total_s": total_s, "n_iter": result.n_iter,
        "converged": result.converged, "inertia": result.inertia, "inertia_ratio": ratio,
        "ratio_vs": ratio_vs, "seeds_cover": seeds_cover, "clusters_found": found,
    }  # fmt: skip


def seeding_experiment(X, centres):
    rows, histories = [], {}
    for init in INITS[::-1]:  # random, k-means++, greedy
        for seed in SEEDS:
            start = time.perf_counter()
            seeds = initial_centroids(X, TRUE_K, init, seed)
            seeding_s = time.perf_counter() - start
            start = time.perf_counter()
            result = kmeans(X, TRUE_K, init=init, seed=seed)
            total_s = time.perf_counter() - start
            cover = len(set(assign(seeds, centres)[0].tolist()))  # true clusters with a seed
            # distinct final centroids that are the nearest one to at least one true centre
            found = len(set(assign(centres, result.centroids)[0].tolist()))
            rows.append(row("seeding", "clustered", init, TRUE_K, N, seed, seeding_s, total_s,
                            result, result.inertia / IDEAL, "ideal", cover, found))
            histories.setdefault(init, result.inertia_history)  # seed 0 for the plot
        mine = rows[-len(SEEDS):]
        print(f"  {init:>16}: seeds cover {np.mean([r['seeds_cover'] for r in mine]):5.1f}, "
              f"found {np.mean([r['clusters_found'] for r in mine]):5.1f} of {TRUE_K}; "
              f"inertia {np.mean([r['inertia_ratio'] for r in mine]):.3f} x ideal", flush=True)
    return rows, histories


def k_experiment(datasets):
    rows = []
    for data, X in datasets.items():
        total_variance = float(((X - X.mean(axis=0)) ** 2).sum(dtype=np.float64))  # k = 1
        for k in KS:
            start = time.perf_counter()
            result = kmeans(X, k, seed=SEED)
            total_s = time.perf_counter() - start
            rows.append(row("k", data, "greedy-k-means++", k, N, SEED, None, total_s, result,
                            result.inertia / total_variance, "k=1"))
            print(f"  {data:>9} k={k:>5}: {total_s:5.1f} s, {result.n_iter:2} iterations",
                  flush=True)
    return rows


def sample_experiment(X):
    rows = []
    for m in SAMPLE_SIZES:
        start = time.perf_counter()
        result = kmeans(X, SAMPLE_K, sample_size=m, seed=SEED)
        rows.append(row("sample", "clustered", "greedy-k-means++", SAMPLE_K, m, SEED, None,
                        time.perf_counter() - start, result, float("nan"), "full data"))
    full = rows[-1]["inertia"]
    for r in rows:
        r["inertia_ratio"] = r["inertia"] / full
        print(f"  sample {r['sample_size']:>7,}: {r['total_s']:5.1f} s, inertia "
              f"{r['inertia_ratio']:.4f} x full", flush=True)
    return rows


def plot(seed_rows, histories, k_rows, sample_rows, path, machine):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (ax_h, ax_t), (ax_i, ax_s) = axes

    for init, history in histories.items():
        mine = [r for r in seed_rows if r["init"] == init]
        label = (f"{init}: seeds cover {np.mean([r['seeds_cover'] for r in mine]):.0f}, "
                 f"found {np.mean([r['clusters_found'] for r in mine]):.0f} of {TRUE_K}")
        ax_h.plot(np.array(history) / IDEAL, "-o", color=COLORS[init], label=label)
    ax_h.axhline(1, color="black", linestyle=":", label="ideal (every point with its own centre)")
    ax_h.set(title=f"Seeding largely decides the final answer (k = true clusters = {TRUE_K}, "
                   f"seed 0)",
             xlabel="Lloyd iteration (0 = right after seeding)", ylabel="inertia / ideal")
    ax_h.legend(fontsize=8)

    for data in ("clustered", "random"):
        mine = [r for r in k_rows if r["data"] == data]
        color = COLORS.get(data, "tab:gray")
        ax_t.plot(KS, [r["total_s"] for r in mine], "-o", color=color, label=data)
        ax_i.plot(KS, [r["inertia_ratio"] for r in mine], "-o", color=color, label=data)
    ax_t.set(title="Build time grows with k (greedy k-means++ + Lloyd)", xscale="log",
             yscale="log", xlabel="k (clusters)", ylabel="seconds")
    ax_i.axvline(TRUE_K, color="tab:purple", linestyle=":", alpha=0.6)
    ax_i.text(TRUE_K * 1.05, 0.9, "true clusters", color="tab:purple", fontsize=8)
    ax_i.set(title="Inertia left vs k (1.0 = one cluster)", xscale="log", ylim=(0, 1),
             xlabel="k (clusters)", ylabel="inertia / inertia at k = 1")

    sizes = [r["sample_size"] for r in sample_rows]
    ax_s.plot(sizes, [r["total_s"] for r in sample_rows], "-o", color="tab:green")
    ax_s.set(title=f"Training on a sample (k = {SAMPLE_K}, inertia on all {N:,} points)",
             xscale="log", xlabel="training sample size", ylabel="seconds", ylim=(0, None))
    ax_s.yaxis.label.set_color("tab:green")
    twin = ax_s.twinx()
    twin.plot(sizes, [r["inertia_ratio"] for r in sample_rows], "--s", color="tab:orange")
    twin.set_ylabel("inertia / inertia with all points", color="tab:orange")
    for ax in (ax_t, ax_i, ax_s):
        ax.grid(True, which="both", alpha=0.3)
    for ax in (ax_t, ax_i):
        ax.legend(fontsize=8)

    fig.text(0.5, 0.005, f"N = {N:,}, D = {DIM}; clustered = {TRUE_K} Gaussian clusters, "
             f"spread {SPREAD}; random = Gaussian; seed {SEED}.\nMachine: {machine}",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    machine = machine_info()
    print(f"Machine: {machine}\n")
    X, centres = clustered_data()
    print("1. Seeding (k = true clusters):")
    seed_rows, histories = seeding_experiment(X, centres)
    print("2. Cost and inertia vs k:")
    random_X = make_random(N, DIM, n_queries=0, seed=SEED).vectors
    k_rows = k_experiment({"clustered": X, "random": random_X})
    print("3. Training on a sample:")
    sample_rows = sample_experiment(X)

    save_csv(seed_rows + k_rows + sample_rows, RESULTS_DIR / "kmeans.csv")
    plot(seed_rows, histories, k_rows, sample_rows, PLOTS_DIR / "kmeans.png", machine)

    print(f"\n{'init':>16} | {'seeding s':>9} {'total s':>7} {'iters':>5} | {'inertia/ideal':>13} | "
          f"{'seeds cover':>11} {'found':>5}   (mean over {len(SEEDS)} seeds)")
    for init in INITS[::-1]:
        mine = [r for r in seed_rows if r["init"] == init]
        mean = lambda key: np.mean([r[key] for r in mine])  # noqa: B023
        print(f"{init:>16} | {mean('seeding_s'):>9.2f} {mean('total_s'):>7.2f} "
              f"{mean('n_iter'):>5.1f} | {mean('inertia_ratio'):>13.3f} | "
              f"{mean('seeds_cover'):>11.1f} {mean('clusters_found'):>5.1f}")
    print(f"\n{'data':>9} {'k':>5} | {'total s':>7} {'iters':>5} | {'inertia / k=1':>13}")
    for r in k_rows:
        print(f"{r['data']:>9} {r['k']:>5} | {r['total_s']:>7.2f} {r['n_iter']:>5} | "
              f"{r['inertia_ratio']:>13.4f}")
    print(f"\n{'sample':>7} | {'total s':>7} | {'inertia / full':>14}")
    for r in sample_rows:
        print(f"{r['sample_size']:>7,} | {r['total_s']:>7.2f} | {r['inertia_ratio']:>14.4f}")
    print("\nWrote benchmarks/results/kmeans.csv and benchmarks/plots/kmeans.png")


if __name__ == "__main__":
    main()
