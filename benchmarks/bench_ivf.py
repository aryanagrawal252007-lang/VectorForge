"""Check (step 13): IVFIndex on 100K vectors, nlist = sqrt(N) = 316.

Questions:
  1. With nprobe = nlist (every cell scanned), are the results exactly FlatIndex's?
  2. What is the smallest nprobe with recall@10 >= 0.95, on clustered and on random data?
  3. How fast is IVF there, compared to brute force?

Recall for every nprobe at once: IVF scans its candidates exactly, so a true neighbour is
found exactly when its cell is among the probed ones. probe(queries, nlist) ranks all cells
for each query; a neighbour whose cell has rank r (0 = nearest centroid) is found for every
nprobe > r. That gives recall@10 for nprobe = 1..nlist from one ranking, instead of 316
searches; the real searches below confirm it at the nprobe values they measure.

Same data as E3 (seed 0, 1,000 queries), so the ground truth comes from the cache.
Run from the repository root:   python benchmarks/bench_ivf.py   (about 3 min)
Writes benchmarks/results/ivf_nprobe.csv (measured rows) and ivf_recall_curve.csv.
bench_ivf_sweep.py extends this to nlist {64, 256, 1024} and to 1K/10K/100K, with plots.
"""

import os

# Same BLAS rule as every bench: one thread (see EXPERIMENTS.md, Methodology).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from common import CACHE_DIR, RESULTS_DIR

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
from vectorforge.indexes.ivf import IVFIndex

N, DIM, N_QUERIES, SEED = 100_000, 128, 1000, 0
K = 10
TARGET = 0.95  # the Check: smallest nprobe with recall@10 >= 0.95
MEASURED_NPROBES = [1, 2, 4, 8, 16, 32, 64]  # plus the smallest nprobe that reaches TARGET
EXACT_QUERIES = 100  # nprobe = nlist is slower than brute force (see DESIGN.md): 100 suffice
MAKERS = {"clustered": make_clustered, "random": make_random}


def recall_curve(index, ds, true_ids, k=K):
    """recall@k for nprobe = 1..nlist (array index p - 1), from one ranking of all cells.

    Needs ids = row numbers (as build_index uses), so true_ids index the cell array.
    """
    nlist = index.nlist
    cell_of = np.empty(ds.n, dtype=np.int64)
    for c in range(nlist):
        cell_of[index.cell_ids(c)] = c
    ranking = index.probe(ds.queries, nlist)  # (Q, nlist): cells, nearest centroid first
    rank_of_cell = np.empty_like(ranking)  # (Q, nlist): the inverse, cell -> its rank
    np.put_along_axis(rank_of_cell, ranking, np.arange(nlist)[None, :], axis=1)
    ranks = np.take_along_axis(rank_of_cell, cell_of[true_ids[:, :k]], axis=1)  # (Q, k)
    found_at = np.bincount(ranks.ravel(), minlength=nlist)  # neighbours first found at p
    return np.cumsum(found_at) / ranks.size


def scanned(index, ranking, nprobe):
    """Mean number of vectors scanned per query with this nprobe."""
    return float(index.cell_sizes[ranking[:, :nprobe]].sum(axis=1).mean())


def run():
    rows, curves, checks = [], [], {}
    for kind, make in MAKERS.items():
        ds = make(N, DIM, n_queries=N_QUERIES, seed=SEED)
        flat = FlatIndex(DIM)
        flat_row = evaluate("flat", flat, ds, k=K, cache_dir=CACHE_DIR)
        rows.append(flat_row | {"data": kind, "nprobe": None, "scanned": ds.n})
        flat_ms = flat_row["mean_ms"]

        ivf = IVFIndex(DIM)
        build_s = build_index(ivf, ds)
        nlist = ivf.nlist
        print(f"{kind}: built nlist = {nlist} in {build_s:.1f} s; cells hold "
              f"{ivf.cell_sizes.min()}-{ivf.cell_sizes.max()} vectors "
              f"(median {np.median(ivf.cell_sizes):.0f})", flush=True)

        # Check 1: every cell scanned = brute force, ids exactly.
        q = ds.queries[:EXACT_QUERIES]
        exact = np.array_equal(ivf.search_batch(q, K, nprobe=nlist)[0], flat.search_batch(q, K)[0])

        # Check 2: the smallest nprobe with recall@10 >= TARGET, from the curve.
        true_ids, _ = ground_truth(ds, GT_K, CACHE_DIR)
        curve = recall_curve(ivf, ds, true_ids)
        smallest = int(np.argmax(curve >= TARGET)) + 1  # curve[-1] = 1.0, so one exists
        checks[kind] = (exact, smallest, curve[smallest - 1], nlist)
        curves += [{"data": kind, "nlist": nlist, "nprobe": p, "recall@10": r}
                   for p, r in enumerate(curve.tolist(), start=1)]

        ranking = ivf.probe(ds.queries, nlist)
        for nprobe in sorted({*MEASURED_NPROBES, smallest}):
            ivf.nprobe = nprobe
            row = measure("ivf", ivf, ds, build_s=build_s, k=K, cache_dir=CACHE_DIR,
                          params={"nlist": nlist, "nprobe": nprobe}, batch_repeats=1)
            gap = abs(row["recall@10"] - curve[nprobe - 1])
            assert gap < 1e-3, f"curve and search disagree at nprobe={nprobe}: {gap}"
            rows.append(row | {"data": kind, "nprobe": nprobe,
                               "scanned": scanned(ivf, ranking, nprobe)})
            print(f"  nprobe {nprobe:>3}: recall@10 {row['recall@10']:.3f}, "
                  f"{row['mean_ms']:.3f} ms/query ({flat_ms / row['mean_ms']:.1f}x flat)",
                  flush=True)
    return add_speedup(rows), curves, checks


def main():
    print(f"Machine: {machine_info()}\n")
    rows, curves, checks = run()
    save_csv(rows, RESULTS_DIR / "ivf_nprobe.csv")
    save_csv(curves, RESULTS_DIR / "ivf_recall_curve.csv")

    print(f"\n{'data':>9} {'nprobe':>6} {'cells':>6} {'scanned':>8} | {'R@1':>5} {'R@10':>5} "
          f"{'R@100':>5} | {'ms':>6} {'p95':>6} {'QPS':>6} {'batch':>6} | {'speedup':>7}")
    for r in rows:
        nprobe = r["nprobe"]  # None for the brute-force row
        cells = f"{100 * nprobe / checks[r['data']][3]:.1f}%" if nprobe else "all"
        seen = f"{r['scanned']:,.0f}"
        print(f"{r['data']:>9} {nprobe or 'flat':>6} {cells:>6} {seen:>8} | "
              f"{r['recall@1']:>5.3f} {r['recall@10']:>5.3f} {r['recall@100']:>5.3f} | "
              f"{r['mean_ms']:>6.3f} {r['p95_ms']:>6.3f} {r['qps']:>6,.0f} "
              f"{r['batch_qps']:>6,.0f} | {r['speedup']:>6.1f}x")

    print("\nCheck:")
    for kind, (exact, smallest, recall, nlist) in checks.items():
        print(f"  {kind:>9}: nprobe = nlist gives FlatIndex's ids on {EXACT_QUERIES} queries: "
              f"{exact}; smallest nprobe with recall@10 >= {TARGET}: {smallest} of {nlist} "
              f"cells (recall@10 {recall:.3f})")
    print("\nWrote benchmarks/results/ivf_nprobe.csv and benchmarks/results/ivf_recall_curve.csv")


if __name__ == "__main__":
    main()
