"""Bench (step 8): top-K selection vs a full sort.

Question: how much faster is `topk` (argpartition, tie repair, sort only K) than
`np.argsort(scores)[:k]`, and how does the gap change with N and K? A third method,
argpartition + sort without the tie repair, shows what the deterministic tie rule costs.

Run from the repository root:   python benchmarks/bench_topk.py
Writes benchmarks/results/topk.csv and benchmarks/plots/topk_speedup.png.
"""

import csv
import os
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vectorforge.topk import topk

HERE = Path(__file__).resolve().parent
NS = [1_000, 10_000, 100_000, 1_000_000]
KS = [1, 10, 100]
REPEATS = {1_000: 200, 10_000: 100, 100_000: 30, 1_000_000: 10}  # fewer runs when slow
SEED = 0


def full_argsort(scores, k):
    """Baseline: sort all N scores, keep the first k. O(N log N)."""
    idx = np.argsort(scores)[:k]
    return idx, scores[idx]


def full_argsort_stable(scores, k):
    """The fair baseline: a stable full sort returns exactly what topk returns (same ties)."""
    idx = np.argsort(scores, kind="stable")[:k]
    return idx, scores[idx]


def argpartition_no_tie_repair(scores, k):
    """topk without the tie repair, to measure what the deterministic tie rule costs."""
    idx = np.argpartition(scores, k - 1)[:k]
    idx = idx[np.argsort(scores[idx])]
    return idx, scores[idx]


METHODS = {
    "argsort": full_argsort,  # must stay first: the speedup baseline
    "argsort_stable": full_argsort_stable,
    "topk": topk,
    "argpartition_no_ties": argpartition_no_tie_repair,
}


def time_ms(fn, scores, k, repeats):
    """Mean and 95th-percentile time of fn(scores, k), in milliseconds."""
    fn(scores, k)  # warm-up: the first call pays one-off costs (allocation, cold caches)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(scores, k)
        times.append((time.perf_counter() - start) * 1e3)
    return float(np.mean(times)), float(np.percentile(times, 95))


def machine_info():
    cpu = platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass  # not Linux: keep the architecture name
    return (
        f"{cpu}, {os.cpu_count()} logical CPUs, "
        f"Python {platform.python_version()}, NumPy {np.__version__}"
    )


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    for n in NS:
        scores = rng.random(n, dtype=np.float32)  # stand-in for one query's distances
        for k in KS:
            # Time only correct code: every method must return the same k smallest values.
            expected = full_argsort(scores, k)[1]
            baseline_ms = None
            for name, fn in METHODS.items():
                assert np.array_equal(fn(scores, k)[1], expected), name
                mean_ms, p95_ms = time_ms(fn, scores, k, REPEATS[n])
                baseline_ms = baseline_ms or mean_ms  # argsort runs first
                rows.append({
                    "n": n, "k": k, "method": name, "repeats": REPEATS[n],
                    "mean_ms": round(mean_ms, 5), "p95_ms": round(p95_ms, 5),
                    "speedup_vs_argsort": round(baseline_ms / mean_ms, 2),
                })
    return rows


def save_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path, machine):
    def series(method, k, field):
        return [r[field] for r in rows if r["method"] == method and r["k"] == k]

    fig, (ax_time, ax_speed) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax_time.plot(NS, series("argsort", 10, "mean_ms"), "k--o", label="argsort (any K)")
    ax_time.plot(NS, series("argsort_stable", 10, "mean_ms"), "--s", color="grey",
                 label="stable argsort (same ties as topk)")
    for k in KS:
        ax_time.plot(NS, series("topk", k, "mean_ms"), "-o", label=f"topk, K = {k}")
        ax_speed.plot(NS, series("topk", k, "speedup_vs_argsort"), "-o", label=f"K = {k}")
    ax_time.set(xscale="log", yscale="log", xlabel="N (number of scores)",
                ylabel="mean time per call (ms)", title="Time per call (log-log)")
    ax_speed.axhline(1, color="grey", linewidth=1)
    ax_speed.set(xscale="log", xlabel="N (number of scores)",
                 ylabel="speedup over argsort (x)", title="topk speedup over full argsort")
    for ax in (ax_time, ax_speed):
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle("Top-K selection: argpartition + sort K vs full argsort")
    fig.text(0.5, 0.005, f"Random float32 scores, seed {SEED}; mean of 10-200 runs after a "
             f"warm-up. Machine: {machine}", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    machine = machine_info()
    print(f"Machine: {machine}\n")
    rows = run()
    save_csv(rows, HERE / "results" / "topk.csv")
    plot(rows, HERE / "plots" / "topk_speedup.png", machine)

    by = {(r["n"], r["k"], r["method"]): r for r in rows}
    print(f"{'N':>9} {'K':>4} | {'argsort':>8} {'stable':>8} {'topk':>8} {'no-ties':>8} | "
          f"{'vs argsort':>10} {'vs stable':>9} | {'topk p95':>8}   (times in ms)")
    for n in NS:
        for k in KS:
            a, s, t, p = (by[(n, k, m)] for m in METHODS)
            print(f"{n:>9,} {k:>4} | {a['mean_ms']:>8.4f} {s['mean_ms']:>8.4f} "
                  f"{t['mean_ms']:>8.4f} {p['mean_ms']:>8.4f} | "
                  f"{t['speedup_vs_argsort']:>9.1f}x {s['mean_ms'] / t['mean_ms']:>8.1f}x | "
                  f"{t['p95_ms']:>8.4f}")
    print("\nWrote benchmarks/results/topk.csv and benchmarks/plots/topk_speedup.png")


if __name__ == "__main__":
    main()
