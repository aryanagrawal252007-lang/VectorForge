"""Bench (step 14): IVF parameter sweep, nlist x nprobe on 1K, 10K and 100K vectors.

Questions:
  1. How do recall@10 and speed trade off as nprobe grows, for each nlist (the curves)?
  2. For a target recall@10 of 0.90, 0.95 or 0.99, which setting is fastest, and how much
     faster than brute force is it, one query at a time and batched?
  3. How do build time and memory grow with nlist and N?

Grid: data {clustered, random} x N {1K, 10K, 100K} x nlist {64, 256, 1024}, skipped when
nlist > N, x nprobe {1, 2, 4, 8, 16, 32, 64}. D = 128, 1,000 queries, seed 0, k = 10: the data
of E3, so the ground truth comes from the cache. Each IVF is trained once and measured at every
nprobe; brute force once per (data, N). Every measured recall@10 is checked against recall_curve
from bench_ivf.py (one ranking of all cells), which also says how many probes a target would
need when nprobe 64 is not enough.

Run from the repository root:   python benchmarks/bench_ivf_sweep.py   (about 10 min)
Redraw the plots and tables from the saved CSVs, without measuring:   ... --replot
Writes benchmarks/results/ivf_sweep.csv (one row per measured setting), ivf_sweep_curves.csv
(recall@10 at every nprobe), ivf_sweep_builds.csv, and benchmarks/plots/ivf_sweep.png,
ivf_sweep_batch.png, ivf_build.png.
"""

import csv
import os
import sys

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_ivf import recall_curve, scanned
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

from vectorforge.datasets import make_clustered, make_random
from vectorforge.evaluation import (
    GT_K,
    add_speedup,
    build_index,
    evaluate,
    ground_truth,
    machine_info,
    measure,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.ivf import TRAIN_POINTS_PER_CELL, IVFIndex

NS = [1_000, 10_000, 100_000]
NLISTS = [64, 256, 1024]
NPROBES = [1, 2, 4, 8, 16, 32, 64]
TARGETS = [0.90, 0.95, 0.99]
DIM, N_QUERIES, SEED, K = 128, 1000, 0, 10
MAKERS = {"clustered": make_clustered, "random": make_random}

# Colours: the first three slots of a colour-blind-checked categorical palette for the three
# nlist curves; one blue ramp, light to dark, for N (an ordered quantity); grey for brute force.
NLIST_COLORS = {64: "#257de0", 256: "#f47230", 1024: "#00b894"}
N_COLORS = {1_000: "#84b9f3", 10_000: "#257de0", 100_000: "#0f4a96"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

SWEEP_CSV = RESULTS_DIR / "ivf_sweep.csv"
CURVES_CSV = RESULTS_DIR / "ivf_sweep_curves.csv"
BUILDS_CSV = RESULTS_DIR / "ivf_sweep_builds.csv"


# Brute force is the baseline of every speedup in its (data, N) group, and cheap to time: 10
# batched calls, so one slow call cannot move it far. (With 3, one slow call once halved the
# batched QPS of clustered 10K: 5,499 against 12,200-12,900 when remeasured four times.)
FLAT_BATCH_REPEATS = 10


def batch_repeats(n, nlist, nprobe):
    """Timed search_batch calls for one IVF setting: 3, or 1 when a query scans more than
    20K vectors on average (a call of 1,000 queries then takes seconds, up to ~19 s at 100K
    with every cell scanned)."""
    return 1 if n * nprobe / nlist > 20_000 else 3


# --- measuring ---------------------------------------------------------------------------


def run():
    rows, curves, builds = [], [], []
    for kind, make in MAKERS.items():
        for n in NS:
            ds = make(n, DIM, n_queries=N_QUERIES, seed=SEED)
            true_ids, _ = ground_truth(ds, GT_K, CACHE_DIR)
            flat = evaluate("flat", FlatIndex(DIM), ds, k=K, cache_dir=CACHE_DIR,
                            batch_repeats=FLAT_BATCH_REPEATS)
            rows.append(flat | {"data": kind, "nlist": None, "nprobe": None, "scanned": n})
            print(f"{kind}, N = {n:,}: brute force {flat['mean_ms']:.3f} ms per query, "
                  f"{flat['batch_qps']:,.0f} QPS batched", flush=True)

            for nlist in NLISTS:
                if nlist > n:
                    print(f"  nlist {nlist}: skipped, more cells than vectors", flush=True)
                    continue
                ivf = IVFIndex(DIM, nlist=nlist)
                build_s = build_index(ivf, ds)
                sizes = ivf.cell_sizes
                builds.append({
                    "data": kind, "n": n, "nlist": nlist, "build_s": build_s,
                    "train_points": min(n, TRAIN_POINTS_PER_CELL * nlist),
                    "cell_min": int(sizes.min()), "cell_median": float(np.median(sizes)),
                    "cell_max": int(sizes.max()),
                    "memory_mb": ivf.nbytes / 1e6, "flat_mb": flat["memory_mb"],
                })  # fmt: skip
                print(f"  nlist {nlist}: built in {build_s:.2f} s, cells hold {sizes.min()}-"
                      f"{sizes.max()} vectors", flush=True)

                curve = recall_curve(ivf, ds, true_ids)
                curves += [{"data": kind, "n": n, "nlist": nlist, "nprobe": p, "recall@10": r}
                           for p, r in enumerate(curve.tolist(), start=1)]
                ranking = ivf.probe(ds.queries, nlist)
                for nprobe in (p for p in NPROBES if p <= nlist):
                    ivf.nprobe = nprobe
                    row = measure("ivf", ivf, ds, build_s=build_s, k=K, cache_dir=CACHE_DIR,
                                  params={"nlist": nlist, "nprobe": nprobe},
                                  batch_repeats=batch_repeats(n, nlist, nprobe))
                    gap = abs(row["recall@10"] - curve[nprobe - 1])
                    assert gap < 1e-3, f"curve and search disagree at {nlist}/{nprobe}: {gap}"
                    rows.append(row | {"data": kind, "nlist": nlist, "nprobe": nprobe,
                                       "scanned": scanned(ivf, ranking, nprobe)})
                    print(f"    nprobe {nprobe:>2}: recall@10 {row['recall@10']:.3f}, "
                          f"{row['mean_ms']:.3f} ms ({flat['mean_ms'] / row['mean_ms']:.1f}x)",
                          flush=True)

    add_speedup(rows)
    flat_batch = {r["dataset"]: r["batch_qps"] for r in rows if r["index"] == "flat"}
    for r in rows:  # batched speedup: brute force gains more from batching than IVF does
        r["batch_speedup"] = r["batch_qps"] / flat_batch[r["dataset"]]
    return rows, curves, builds


def load_csv(path):
    """Rows of a CSV written by save_csv, with numbers turned back into int or float."""

    def value(text):
        if text == "":
            return None
        for kind in (int, float):
            try:
                return kind(text)
            except ValueError:
                pass
        return text

    with open(path, newline="") as f:
        return [{key: value(text) for key, text in row.items()} for row in csv.DictReader(f)]


# --- tables ------------------------------------------------------------------------------


def smallest_reaching(rows, kind, n, nlist, target):
    """The measured setting with the smallest nprobe reaching target, or None."""
    hits = [r for r in rows if r["index"] == "ivf" and (r["data"], r["n"], r["nlist"])
            == (kind, n, nlist) and r["recall@10"] >= target]
    return min(hits, key=lambda r: r["nprobe"], default=None)


def needed(curves, kind, n, nlist, target):
    """Smallest nprobe reaching target by the recall curve (any nprobe up to nlist)."""
    return next(c["nprobe"] for c in curves if (c["data"], c["n"], c["nlist"])
                == (kind, n, nlist) and c["recall@10"] >= target)  # the curve ends at 1.0


def report(rows, curves, builds):
    flat = {(r["data"], r["n"]): r for r in rows if r["index"] == "flat"}
    built = [(b["data"], b["n"], b["nlist"]) for b in builds]

    print("\nBrute force, the baseline:")
    for (kind, n), r in flat.items():
        print(f"  {kind:>9}, N = {n:>7,}: {r['mean_ms']:.3f} ms per query ({r['qps']:,.0f} QPS) "
              f"one at a time, {r['batch_qps']:,.0f} QPS batched")

    print("\nSmallest nprobe (of 1-64) reaching each recall@10 target, and its speedup over brute "
          "force: one query at a time / batched")
    print(f"{'data':>9} {'N':>7} {'nlist':>5} | "
          + " | ".join(f"{f'recall@10 >= {t:.2f}':<24}" for t in TARGETS))
    for kind, n, nlist in built:
        cells = []
        for t in TARGETS:
            r = smallest_reaching(rows, kind, n, nlist, t)
            if r is None:
                cells.append(f"not reached (needs {needed(curves, kind, n, nlist, t)})")
            else:
                cells.append(f"nprobe {r['nprobe']:>2}: {r['speedup']:>4.1f}x / "
                             f"{r['batch_speedup']:.1f}x")
        print(f"{kind:>9} {n:>7,} {nlist:>5} | " + " | ".join(f"{c:<24}" for c in cells))

    print("\nFastest setting (nlist/nprobe) per target, against brute force at the same data "
          "and N")
    print(f"{'':>9} {'':>7} {'':>6} | {'one query at a time':<40} | batched (1,000 queries)")
    print(f"{'data':>9} {'N':>7} {'target':>6} | {'setting':>9} {'R@10':>5} {'scanned':>7} "
          f"{'ms':>6} {'speedup':>8} | {'setting':>9} {'QPS':>8} {'speedup':>8}")
    for kind, n in flat:
        for t in TARGETS:
            hits = [r for r in rows if r["index"] == "ivf" and r["data"] == kind and r["n"] == n
                    and r["recall@10"] >= t]
            if not hits:
                print(f"{kind:>9} {n:>7,} {t:>6.2f} | not reached")
                continue
            s = min(hits, key=lambda r: r["mean_ms"])
            b = max(hits, key=lambda r: r["batch_qps"])
            print(f"{kind:>9} {n:>7,} {t:>6.2f} | {s['nlist']:>4}/{s['nprobe']:<4} "
                  f"{s['recall@10']:>5.3f} {s['scanned']:>7,.0f} {s['mean_ms']:>6.3f} "
                  f"{s['speedup']:>7.1f}x | {b['nlist']:>4}/{b['nprobe']:<4} "
                  f"{b['batch_qps']:>8,.0f} {b['batch_speedup']:>7.1f}x")

    print("\nBuild and memory (memory depends only on N and nlist, so it is the same for both "
          "data)")
    print(f"{'data':>9} {'N':>7} {'nlist':>5} | {'trained on':>10} {'cells: min':>10} "
          f"{'median':>6} {'max':>5} | {'build s':>7} | {'IVF MB':>7} {'flat MB':>7} {'extra':>6}")
    for b in builds:
        extra = 100 * (b["memory_mb"] / b["flat_mb"] - 1)
        print(f"{b['data']:>9} {b['n']:>7,} {b['nlist']:>5} | {b['train_points']:>10,} "
              f"{b['cell_min']:>10} {b['cell_median']:>6.0f} {b['cell_max']:>5} | "
              f"{b['build_s']:>7.2f} | {b['memory_mb']:>7.2f} {b['flat_mb']:>7.2f} {extra:>5.1f}%")


# --- plots -------------------------------------------------------------------------------


def plain_log_axis(axis, fmt):
    """Log scale ticked at 1, 2 and 5 x 10^k and written as plain numbers (2,000, not 2x10^3)."""
    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_formatter(NullFormatter())


def style(ax):
    """Recessive axes: light grid behind the data, no top or right frame."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8)


def plot_sweep(rows, column, what, path, machine):
    """Recall@10 (x) against QPS (y, log): one curve per nlist, nprobe 1 -> 64 left to right."""
    fig, axes = plt.subplots(len(MAKERS), len(NS), figsize=(14, 8.2), sharex=True)
    for i, kind in enumerate(MAKERS):
        for j, n in enumerate(NS):
            ax = axes[i, j]
            base = next(r for r in rows
                        if r["index"] == "flat" and (r["data"], r["n"]) == (kind, n))
            ax.axhline(base[column], color=MUTED, linestyle="--", linewidth=1.2,
                       label="brute force")
            for nlist in NLISTS:
                mine = sorted((r for r in rows if r["index"] == "ivf" and
                               (r["data"], r["n"], r["nlist"]) == (kind, n, nlist)),
                              key=lambda r: r["nprobe"])
                if not mine:
                    continue
                ax.plot([r["recall@10"] for r in mine], [r[column] for r in mine], "-o",
                        color=NLIST_COLORS[nlist], linewidth=1.6, markersize=5.5,
                        markeredgecolor="white", markeredgewidth=0.8, label=f"nlist {nlist}")
                for r, dx in ((mine[0], 5), (mine[-1], -5)):  # label only the two ends
                    ax.annotate(f"{r['nprobe']}", (r["recall@10"], r[column]), fontsize=7,
                                color=MUTED, textcoords="offset points", xytext=(dx, 5),
                                ha="left" if dx > 0 else "right")
            ax.set(yscale="log", xlim=(0, 1.03))
            plain_log_axis(ax.yaxis, lambda v: f"{v:,.0f}")
            ax.set_title(f"{kind}, N = {n:,}", fontsize=10, color=TEXT)
            style(ax)
            if i == len(MAKERS) - 1:
                ax.set_xlabel("recall@10", color=TEXT)
            if j == 0:
                ax.set_ylabel(f"queries per second, {what} (log)", color=TEXT)
    legend = {}  # label -> handle, from every panel (nlist 1024 is not built at N = 1K)
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        legend |= dict(zip(labels, handles, strict=True))
    fig.legend(legend.values(), legend.keys(), loc="upper center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"IVF: recall@10 against speed, {what} (k = {K}). Each curve is one nlist; "
                 f"points are nprobe 1, 2, 4, ..., 64 (the ends are labelled)", color=TEXT)
    fig.text(0.5, 0.005, f"Above the dashed line = faster than brute force. D = {DIM}, "
             f"{N_QUERIES} queries, seed {SEED}. Machine: {machine}", ha="center", fontsize=8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_build(builds, path, machine):
    """Build time and memory overhead against nlist, one line per N."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    for n in NS:
        for kind, dashes in (("clustered", "-"), ("random", "--")):
            mine = [b for b in builds if (b["data"], b["n"]) == (kind, n)]
            left.plot([b["nlist"] for b in mine], [b["build_s"] for b in mine], dashes,
                      marker="o", color=N_COLORS[n], linewidth=1.6, markersize=5.5,
                      markeredgecolor="white", markeredgewidth=0.8, label=f"N = {n:,}, {kind}")
        mine = [b for b in builds if (b["data"], b["n"]) == ("clustered", n)]
        right.plot([b["nlist"] for b in mine],
                   [100 * (b["memory_mb"] / b["flat_mb"] - 1) for b in mine], "-o",
                   color=N_COLORS[n], linewidth=1.6, markersize=5.5, markeredgecolor="white",
                   markeredgewidth=0.8, label=f"N = {n:,}")
    left.set(xscale="log", yscale="log", xticks=NLISTS, xticklabels=[str(x) for x in NLISTS])
    plain_log_axis(left.yaxis, lambda v: f"{v:g}")
    left.set_xlabel("nlist (cells)", color=TEXT)
    left.set_ylabel("build time, s (log)", color=TEXT)
    left.set_title("Build time: k-means + assigning every vector", fontsize=10, color=TEXT)
    right.set(xscale="log", xticks=NLISTS, xticklabels=[str(x) for x in NLISTS])
    right.set_xlabel("nlist (cells)", color=TEXT)
    right.set_ylabel("extra memory over brute force, %", color=TEXT)
    right.set_title("Memory: 16 B per vector + nlist x D x 4 B of centroids", fontsize=10,
                    color=TEXT)
    for ax in (left, right):
        style(ax)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(fontsize=8, frameon=False)
    fig.text(0.5, 0.005, f"D = {DIM}, seed {SEED}; k-means trains on min(N, "
             f"{TRAIN_POINTS_PER_CELL} x nlist) points. Machine: {machine}", ha="center",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    machine = machine_info()
    if "--replot" in sys.argv[1:]:
        rows, curves, builds = (load_csv(p) for p in (SWEEP_CSV, CURVES_CSV, BUILDS_CSV))
    else:
        print(f"Machine: {machine}\n")
        rows, curves, builds = run()
        save_csv(rows, SWEEP_CSV)
        save_csv(curves, CURVES_CSV)
        save_csv(builds, BUILDS_CSV)
    plot_sweep(rows, "qps", "one query at a time", PLOTS_DIR / "ivf_sweep.png", machine)
    plot_sweep(rows, "batch_qps", "batched", PLOTS_DIR / "ivf_sweep_batch.png", machine)
    plot_build(builds, PLOTS_DIR / "ivf_build.png", machine)
    report(rows, curves, builds)
    print("\nWrote benchmarks/results/ivf_sweep*.csv and benchmarks/plots/ivf_sweep*.png, "
          "ivf_build.png")


if __name__ == "__main__":
    main()
