"""Bench (step 24): LSH with random hyperplanes, L tables x b bits, with and without multi-probe.

Questions:
  1. How do recall, latency and memory depend on the number of tables and of bits?
  2. Does the formula 1 - (1 - p^b)^L with p = 1 - angle / pi predict recall and vectors scanned?
  3. What does multi-probe add: 2, 3, 5 or 9 buckets per table (the query's own, and others with one
     bit flipped)? What do extra tables cost instead, in time and memory, for the same recall?
  4. Which setting is fastest for a recall of 0.90, 0.95 and 0.99, against IVF and HNSW?

Data: clustered (100 clusters) and random, 100K x 128, seed 0, l2, k = 10, 1,000 queries. Every query
is asked once, alone, and that one pass gives both the times and the answers. IVF (256 cells, the
best of E5) and HNSW (the defaults) are built and measured in the same run. Every index uses 1 thread,
to build and to search: one BLAS thread, no n_threads, and the program may use one performance core
only. Brute force is timed before and after the sweep, to see whether the computer slowed down.

The formula: the angle of every true neighbour of every query, seen from the mean of the vectors like
in the index (l2); the probability for each; then the mean of those probabilities.

Equal recall: for a multi-probe setting, the formula says how many tables with 1 bucket each have the
same recall. That index is built too, and both are timed one right after the other.

Run from the repository root:   python benchmarks/bench_lsh.py   (about 4 min)
Test the script on 2K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/lsh.csv, lsh_equal.csv, lsh_bits.csv and benchmarks/plots/lsh.png.
"""

import os
import sys
import time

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
    TARGETS,
    TEXT,
    K,
    dataset,
    line,
    performance_cores,
    pick,
    ticks_at,
)
from bench_ivf_sweep import MUTED, load_csv, plain_log_axis, style
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.evaluation import (
    GT_K,
    build_index,
    ground_truth,
    latency_stats,
    machine_info,
    recall_at_k,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex
from vectorforge.indexes.lsh import MAX_TABLES, LSHIndex, hit_probability

N = 2_000 if QUICK else 100_000
KINDS = ["clustered", "random"]
TABLES, BITS = [1, 4, 8, 16, 32], [8, 12, 16, 20]
PROBES = {"clustered": [1, 2, 3, 5, 9], "random": [1, 9]}  # random is a control
EQUAL = [(b, t, p) for b in (8, 12, 16) for t in (4, 8, 16) for p in (3, 9)]  # clustered only
NPROBES, EF_SEARCHES = [1, 2, 4, 8, 16, 32, 64], [10, 20, 50, 100, 200, 400]
NLIST = 32 if QUICK else 256
ANGLE_BINS = 3_600  # 0.05 degrees each
BIT_COLORS = {8: "#84b9f3", 12: "#4a97e8", 16: "#1f66bd", 20: "#0b3266"}  # one hue, light to dark
BIT_MARKERS = {8: "o", 12: "s", 16: "^", 20: "D"}
PROBE_COLORS = {1: "#f9b999", 2: "#f58f5a", 3: "#d95f1f", 5: "#a0420f", 9: "#5e2507"}
PROBE_MARKERS = {1: "o", 2: "s", 3: "^", 5: "D", 9: "v"}


# --- the formula ----------------------------------------------------------------------------


class Angles:
    """The angles between queries and vectors, seen from the mean of the vectors."""

    def __init__(self, ds, true):
        centre = ds.vectors.mean(axis=0)
        X, Q = ds.vectors - centre, ds.queries - centre
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        self.edges = np.linspace(0, np.pi, ANGLE_BINS + 1)
        self.middles = (self.edges[1:] + self.edges[:-1]) / 2
        self.counts = np.zeros(ANGLE_BINS)  # of all pairs: 100 million angles do not fit into memory
        for start in range(0, len(Q), 50):
            angles = np.arccos(np.clip(Q[start : start + 50] @ X.T, -1, 1))
            self.counts += np.histogram(angles, self.edges)[0]
        self.counts /= len(Q)  # per query
        self.near = np.arccos(np.clip(np.einsum("qkd,qd->qk", X[true], Q), -1, 1))  # (Q, K)

    def recall(self, n_bits, n_tables):
        return float(hit_probability(self.near, n_bits, n_tables).mean())

    def scanned(self, n_bits, n_tables):
        return float(self.counts @ hit_probability(self.middles, n_bits, n_tables))

    def tables_for(self, n_bits, recall):
        """The number of tables, not rounded, that needs one bucket each for this recall."""
        if not 0 < recall < 0.999:
            return None  # at a recall of 1 every larger number would do as well
        low, high = 0.0, 1e6
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if self.recall(n_bits, middle) < recall else (low, middle)
        return high


def bit_agreement(ds, kind):
    """The step's check on real pairs: the share of equal bits against 1 - angle / pi."""
    index = LSHIndex(DIM, n_tables=32, n_bits=20, seed=SEED)
    index.build(np.arange(ds.n), ds.vectors)
    X, Q = ds.vectors[: 20 * ds.n_queries], ds.queries
    hasher = index._hasher
    x_sides, q_sides = (hasher.distances(A).reshape(len(A), -1) >= 0 for A in (X, Q))
    X, Q = X - hasher.centre, Q - hasher.centre
    angles = np.degrees(np.arccos(np.clip(
        (Q @ X.T) / np.linalg.norm(Q, axis=1)[:, None] / np.linalg.norm(X, axis=1), -1, 1)))  # fmt: skip
    # Equal bits of +1/-1 vectors: (their dot product + number of bits) / 2.
    signs_x, signs_q = (2 * sides.astype(np.float32) - 1 for sides in (x_sides, q_sides))
    equal = (signs_q @ signs_x.T / signs_x.shape[1] + 1) / 2
    rows = []
    for low in range(0, 180, 10):
        some = (angles >= low) & (angles < low + 10)
        if some.sum() >= 100:
            rows.append({"data": kind, "from_deg": low, "to_deg": low + 10, "pairs": int(some.sum()),
                         "equal_bits": float(equal[some].mean()),
                         "formula": float((1 - angles[some] / 180).mean())})  # fmt: skip
    return rows


# --- measuring ---------------------------------------------------------------------------------


def ask(index, queries, true, **options):
    """Every query once, alone: its times and its answers."""
    for query in queries[:5]:
        index.search(query, K, **options)
    ids, ms = [], []
    for query in queries:
        start = time.perf_counter()
        found = index.search(query, K, **options)[0]
        ms.append(1e3 * (time.perf_counter() - start))
        ids.append(found)
    ids = np.array(ids)
    return {"recall": recall_at_k(ids, true, K), "short": int((ids < 0).any(axis=1).sum()),
            **latency_stats(ms)}  # fmt: skip


def row(kind, name, index, build_s, flat, answers, **settings):
    """One line of lsh.csv. extra_mb: what the index needs beyond brute force (the vectors, ids and
    lengths), so for LSH the tables, the planes and the mean."""
    empty = dict.fromkeys(("tables", "bits", "buckets", "setting", "expected_recall", "scanned",
                           "expected_scanned", "same_as_tables", "same_as_scanned"))  # fmt: skip
    return {"data": kind, "n": N, "index": name, **empty, **settings, **answers, "build_s": build_s,
            "memory_mb": index.nbytes / 1e6, "extra_mb": (index.nbytes - flat.nbytes) / 1e6}  # fmt: skip


def measure(kind):
    ds = dataset(kind, N)
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    angles, flat = Angles(ds, true), FlatIndex(DIM)
    flat_s = build_index(flat, ds)
    rows = [row(kind, "flat", flat, flat_s, flat, ask(flat, ds.queries, true), setting=0)]
    for n_tables in TABLES:
        for n_bits in BITS:
            index = LSHIndex(DIM, n_tables=n_tables, n_bits=n_bits, seed=SEED)
            build_s = build_index(index, ds)
            for n_probes in PROBES[kind]:
                index.n_probes = n_probes
                answers = ask(index, ds.queries, true)
                scanned = float(np.mean([len(ids) for ids in index.candidates(ds.queries)]))
                expected = {"scanned": scanned}
                if n_probes == 1:
                    expected |= {"expected_recall": angles.recall(n_bits, n_tables),
                                 "expected_scanned": angles.scanned(n_bits, n_tables)}  # fmt: skip
                else:
                    same = angles.tables_for(n_bits, answers["recall"])
                    if same is not None:
                        expected |= {"same_as_tables": same,
                                     "same_as_scanned": angles.scanned(n_bits, same)}  # fmt: skip
                rows.append(row(kind, "lsh", index, build_s, flat, answers, tables=n_tables,
                                bits=n_bits, buckets=n_probes, **expected))  # fmt: skip
        print(f"  {kind}, {n_tables} tables: after {time.perf_counter() - START:.0f} s", flush=True)
    rows.append(row(kind, "flat again", flat, flat_s, flat, ask(flat, ds.queries, true), setting=0))
    ivf, hnsw = IVFIndex(DIM, nlist=NLIST), HNSWIndex(DIM)
    build_s = build_index(ivf, ds)
    for nprobe in (p for p in NPROBES if p <= NLIST):
        scanned = float(ivf.cell_sizes[ivf.probe(ds.queries, nprobe)].sum(axis=1).mean())
        rows.append(row(kind, "ivf", ivf, build_s, flat, ask(ivf, ds.queries, true, nprobe=nprobe),
                        setting=nprobe, scanned=scanned))  # fmt: skip
    build_s = build_index(hnsw, ds)
    for ef in EF_SEARCHES:
        rows.append(row(kind, "hnsw", hnsw, build_s, flat,
                        ask(hnsw, ds.queries, true, ef_search=ef), setting=ef))  # fmt: skip
    equal = equal_recall(ds, true, angles, flat) if kind == "clustered" else []
    print(f"  {kind}: done after {time.perf_counter() - START:.0f} s", flush=True)
    return rows, equal, bit_agreement(ds, kind)


def equal_recall(ds, true, angles, flat):
    """Multi-probe against extra tables with 1 bucket each, at the same recall."""
    rows = []
    for n_bits, n_tables, n_probes in EQUAL:
        index = LSHIndex(DIM, n_tables=n_tables, n_bits=n_bits, n_probes=n_probes, seed=SEED)
        build_s = build_index(index, ds)
        recall = recall_at_k(index.search_batch(ds.queries, K)[0], true, K)
        same = angles.tables_for(n_bits, recall)
        if same is None or same > MAX_TABLES:
            continue  # it finds (almost) everything: no number of tables is "as many as needed"
        other = LSHIndex(DIM, n_tables=max(1, round(same)), n_bits=n_bits, n_probes=1, seed=SEED)
        both = {"bits": n_bits, "tables": n_tables, "buckets": n_probes, "other_tables": other.n_tables}
        other_build_s = build_index(other, ds)
        for prefix, one, built in (("", index, build_s), ("other_", other, other_build_s)):
            answers = ask(one, ds.queries, true)
            both |= {f"{prefix}recall": answers["recall"], f"{prefix}ms": answers["mean_ms"],
                     f"{prefix}scanned": float(np.mean([len(c) for c in one.candidates(ds.queries)])),
                     f"{prefix}extra_mb": (one.nbytes - flat.nbytes) / 1e6,
                     f"{prefix}build_s": built}  # fmt: skip
        rows.append(both)
    return rows


def run():
    all_cpus = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {performance_cores()[0]})
    rows, equal, bits = [], [], []
    for kind in KINDS:
        for all_rows, more in zip((rows, equal, bits), measure(kind), strict=True):
            all_rows += more
    os.sched_setaffinity(0, all_cpus)
    return rows, equal, bits


# --- tables and plot ---------------------------------------------------------------------------------


def series(rows, kind):
    """What is compared: name -> its rows on this data."""
    return {
        "LSH, 1 bucket per table": pick(rows, data=kind, index="lsh", buckets=1),
        "LSH, multi-probe": [r for r in pick(rows, data=kind, index="lsh") if r["buckets"] > 1],
        "IVF": pick(rows, data=kind, index="ivf"),
        "HNSW": pick(rows, data=kind, index="hnsw"),
    }


def frontier(rows):
    """The rows worth using: no other one is faster and has at least the same recall."""
    best = []
    for r in sorted(rows, key=lambda r: (r["mean_ms"], -r["recall"])):
        if not best or r["recall"] > best[-1]["recall"]:
            best.append(r)
    return best


def named(r):
    if r["index"] == "lsh":
        more = f", {r['buckets']} buckets" if r["buckets"] > 1 else ""
        return f"{r['tables']} tables, {r['bits']} bits{more}"
    return f"nprobe {r['setting']}" if r["index"] == "ivf" else f"ef_search {r['setting']}"


def report(rows, equal, bits):
    for kind in KINDS:
        flat, again = (pick(rows, data=kind, index=name)[0] for name in ("flat", "flat again"))
        print(f"\n{kind}: brute force {flat['mean_ms']:.3f} ms before the sweep, {again['mean_ms']:.3f} after")
        for n_probes in PROBES[kind]:
            print(f"\n{kind}, {n_probes} bucket(s) per table: recall@10 / vectors scanned / ms\n| b | "
                  + " | ".join(f"L = {t}" for t in TABLES) + " |\n|---:|" + "---:|" * len(TABLES))  # fmt: skip
            for n_bits in BITS:
                mine = pick(rows, data=kind, index="lsh", bits=n_bits, buckets=n_probes)
                print(f"| {n_bits} | " + " | ".join(
                    f"{r['recall']:.3f} / {r['scanned']:,.0f} / {r['mean_ms']:.3f}" for r in mine) + " |")  # fmt: skip
        one = pick(rows, data=kind, index="lsh", buckets=1)
        gaps = [r["recall"] - r["expected_recall"] for r in one]
        worst = one[int(np.argmax(np.abs(gaps)))]
        print(f"\nRecall minus the formula: from {min(gaps):+.3f} to {max(gaps):+.3f}, mean size "
              f"{np.mean(np.abs(gaps)):.3f}; the largest at {named(worst)}: {worst['recall']:.3f} against "
              f"{worst['expected_recall']:.3f}")  # fmt: skip
        ratios = [r["scanned"] / r["expected_scanned"] for r in one if r["expected_scanned"] >= 10]
        print(f"Scanned / formula, where it says at least 10: {min(ratios):.2f} to {max(ratios):.2f}")
        lsh = pick(rows, data=kind, index="lsh")
        slope, fixed = np.polyfit([r["scanned"] for r in lsh], [r["mean_ms"] for r in lsh], 1)
        print(f"Time: {fixed:.3f} ms + {1e3 * slope:.3f} us per vector scanned (all LSH settings)")
        print("\n9 buckets per table have the recall of so many times as many tables with 1 bucket (and "
              "scan x times as many vectors as those)\n| b | "
              + " | ".join(f"L = {t}" for t in TABLES) + " |\n|---:|" + "---:|" * len(TABLES))  # fmt: skip
        for n_bits in BITS:
            mine = pick(rows, data=kind, index="lsh", bits=n_bits, buckets=9)
            print(f"| {n_bits} | " + " | ".join(
                "-" if r["same_as_tables"] is None else
                f"{r['same_as_tables'] / r['tables']:.1f} ({r['scanned'] / r['same_as_scanned']:.2f}x)"
                for r in mine) + " |")  # fmt: skip
        print(f"\nQueries of {N_QUERIES:,} with fewer than {K} results (1 / 9 buckets per table)\n| b | "
              + " | ".join(f"L = {t}" for t in TABLES) + " |\n|---:|" + "---:|" * len(TABLES))  # fmt: skip
        for n_bits in BITS:
            pairs = [[pick(rows, data=kind, index="lsh", bits=n_bits, tables=t, buckets=p)[0]["short"]
                      for p in (1, 9)] for t in TABLES]  # fmt: skip
            print(f"| {n_bits} | " + " | ".join(f"{a} / {b}" for a, b in pairs) + " |")
        print(f"\nFastest setting per target, {kind}\n| recall@10 >= | index | setting | recall@10 | scanned | "
              "ms | p95 ms | speedup | extra MB | build s |\n|---:|---|---|" + "---:|" * 7)  # fmt: skip
        for target in TARGETS:
            for name, mine in series(rows, kind).items():
                good = [r for r in mine if r["recall"] >= target]
                if not good:
                    top = max(mine, key=lambda r: r["recall"])
                    print(f"| {target:.2f} | {name} | not reached; best {top['recall']:.3f} |" + " |" * 7)
                    continue
                r = min(good, key=lambda r: r["mean_ms"])
                scanned = "-" if r["scanned"] is None else f"{r['scanned']:,.0f}"
                print(f"| {target:.2f} | {name} | {named(r)} | {r['recall']:.3f} | {scanned} | "
                      f"{r['mean_ms']:.3f} | {r['p95_ms']:.3f} | {flat['mean_ms'] / r['mean_ms']:.1f}x | "
                      f"{r['extra_mb']:.1f} | {r['build_s']:.2f} |")  # fmt: skip
    print("\nThe smallest memory per target and buckets per table (clustered)\n| recall@10 >= | "
          + " | ".join(f"{p}" for p in PROBES["clustered"]) + " |\n|---:|" + "---|" * 5)  # fmt: skip
    for target in TARGETS:
        cells = []
        for p in PROBES["clustered"]:
            good = [r for r in pick(rows, data="clustered", index="lsh", buckets=p) if r["recall"] >= target]
            r = min(good, key=lambda r: (r["tables"], r["mean_ms"]), default=None)
            cells.append("-" if r is None else f"{r['tables']} tables, {r['bits']} bits: "
                         f"{r['extra_mb']:.1f} MB, {r['mean_ms']:.3f} ms")  # fmt: skip
        print(f"| {target:.2f} | " + " | ".join(cells) + " |")
    print("\nEqual recall: multi-probe against extra tables with 1 bucket each (clustered)\n| bits | tables x "
          "buckets | extra tables | recall@10 | scanned | ms | extra MB | build s |\n|---:|---:|---:|" + "---:|" * 5)  # fmt: skip
    for r in equal:
        print(f"| {r['bits']} | {r['tables']} x {r['buckets']} | {r['other_tables']} x 1 | " + " | ".join(
            f"{r[key]:{form}} / {r['other_' + key]:{form}}" for key, form in (
                ("recall", ".3f"), ("scanned", ",.0f"), ("ms", ".3f"), ("extra_mb", ".1f"), ("build_s", ".2f")))
            + " |")  # fmt: skip
    print("\nBuild time in seconds and memory beyond the vectors (clustered)\n| b | "
          + " | ".join(f"L = {t}" for t in TABLES) + " |\n|---:|" + "---:|" * len(TABLES))  # fmt: skip
    for n_bits in BITS:
        mine = pick(rows, data="clustered", index="lsh", bits=n_bits, buckets=1)
        print(f"| {n_bits} | " + " | ".join(f"{r['build_s']:.2f} s, {r['extra_mb']:.1f} MB" for r in mine) + " |")
    print("\nThe check: share of equal bits, 640 planes\n| data | angle | pairs | measured | 1 - angle / pi |\n"
          "|---|---|---:|---:|---:|")  # fmt: skip
    for r in bits:
        print(f"| {r['data']} | {r['from_deg']}-{r['to_deg']} | {r['pairs']:,} | {r['equal_bits']:.3f} | "
              f"{r['formula']:.3f} |")  # fmt: skip


def plot(rows, path, machine):
    fig, ((formula, memory), below) = plt.subplots(2, 2, figsize=(12.5, 10))
    for n_bits in BITS:
        mine = pick(rows, data="clustered", index="lsh", bits=n_bits, buckets=1)
        color = BIT_COLORS[n_bits]
        look = line(color, BIT_MARKERS[n_bits], f"{n_bits} bits") | {"linestyle": "none", "markersize": 7}
        formula.plot(TABLES, [r["expected_recall"] for r in mine], color=color, linewidth=1.4)
        formula.plot(TABLES, [r["recall"] for r in mine], **look)
    formula.set_title("clustered data, 1 bucket per table: measured (points), formula (lines)",
                      fontsize=10, color=TEXT)  # fmt: skip
    formula.set_xlabel("tables (log)", color=TEXT)
    for n_probes in PROBES["clustered"]:
        mine = pick(rows, data="clustered", index="lsh", bits=16, buckets=n_probes)
        label = f"{n_probes} bucket{'s' if n_probes > 1 else ''} per table"
        memory.plot([r["extra_mb"] for r in mine], [r["recall"] for r in mine],
                    **line(PROBE_COLORS[n_probes], PROBE_MARKERS[n_probes], label))  # fmt: skip
    memory.set_title("clustered data, 16 bits: 1, 4, 8, 16 and 32 tables", fontsize=10, color=TEXT)
    memory.set_xlabel("memory beyond the vectors, MB (log)", color=TEXT)
    for ax in (formula, memory):
        ax.set(xscale="log")
    ticks_at(formula.xaxis, TABLES)
    plain_log_axis(memory.xaxis, lambda v: f"{v:g}")
    blue = {"markeredgecolor": "#257de0"}
    looks = {
        "LSH, 1 bucket per table": line("#257de0", "o", "") | blue | {"markerfacecolor": "white", "linestyle": "--"},
        "LSH, multi-probe": line("#257de0", "o", ""),
        "IVF": line("#f47230", "s", ""),
        "HNSW": line("#00b894", "^", ""),
    }  # fmt: skip
    for ax, kind in zip(below, KINDS, strict=True):
        for name, mine in series(rows, kind).items():
            best = frontier(mine)
            ax.plot([r["mean_ms"] for r in best], [r["recall"] for r in best], **looks[name] | {"label": name})
        flat = pick(rows, data=kind, index="flat")[0]["mean_ms"]
        ax.axvline(flat, color=MUTED, linestyle=":", linewidth=1.2, label="brute force (recall 1)")
        ax.set(xscale="log")
        plain_log_axis(ax.xaxis, lambda v: f"{v:g}")
        ax.set_title(f"{kind} data: the best settings of each index", fontsize=10, color=TEXT)
        ax.set_xlabel("ms per query, one at a time (log)", color=TEXT)
    for ax in (formula, memory, *below):
        style(ax)
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("recall@10", color=TEXT)
        ax.legend(fontsize=8.5, frameon=True, framealpha=0.9, edgecolor="none", labelcolor=TEXT)
    fig.suptitle("LSH with random hyperplanes: tables, bits and multi-probe, against IVF and HNSW", color=TEXT)
    fig.text(0.5, 0.005, f"N = {N:,}, D = {DIM}, l2, k = {K}, {N_QUERIES:,} queries, one seed ({SEED}), 1 thread for every "
             "index. The time axes differ. Bottom: only settings that no other of the same line beats in both time and "
             f"recall.\nMachine: {machine}", ha="center", fontsize=8, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    files = [results / f"{name}.csv" for name in ("lsh", "lsh_equal", "lsh_bits")]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        for found, file in zip(run(), files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - START:.0f} s")
    rows, equal, bits = (load_csv(file) for file in files)  # report what was saved
    report(rows, equal, bits)
    plot(rows, plots / "lsh.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, and lsh.png in {plots}")


START = time.perf_counter()
if __name__ == "__main__":
    main()
