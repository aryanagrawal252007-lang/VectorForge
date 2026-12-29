"""Bench (step 27): IVF-PQ with re-ranking, against IVF that reads int8 or float32 vectors directly.

Questions:
  1. How does recall grow with `rerank`, if the candidates are scored again with int8 or with float32?
  2. At equal recall, is IVF-PQ faster than IVF with int8? From how many scanned vectors on? How much of
     that is due to the codes, and how much to keeping them in the order of the cells?
  3. How many bytes per vector does every index need, and for what?
  4. What does re-ranking from the disk (memory-mapped vectors) cost, with files that are not in
     memory (cold) and files that are (warm)? What is then in RAM, and what on the disk?

Data: clustered (100 clusters) and random, 100K x 128, seed 0, l2, k = 10. 256 cells for every IVF, and
m = 16. 1,000 queries, or 300 on random data, where every search scans many more vectors. Every query
is asked alone. One thread for everything: one BLAS thread, no n_threads, and the program may use one
performance core only. Brute force is timed before and after, to see whether the computer slowed down.

Equal recall: for every target, the smallest nprobe with which each kind of index reaches it (for
IVF-PQ: with each `rerank`, and then the fastest). They are timed taking turns, because differences
between them can be small.

"IVF, int8, in cell order" is not an index of VectorForge. It is written here, to see what IVF would gain
from keeping its int8 vectors in the order of the cells, as IVF-PQ keeps its codes.

Cold: before every load the system is told to forget the files, and only the first query after the load
is timed. Warm: the files are in the system's cache. "First" is again the first query after a load,
which still has to connect the pages to the program; "later" is after 1,000 queries.

Run from the repository root:   python benchmarks/bench_ivf_pq.py
Test the script on 4K vectors: ... --quick. Redraw from the saved CSVs: ... --replot.
Writes benchmarks/results/ivf_pq.csv, ivf_pq_equal.csv, ivf_pq_layout.csv, ivf_pq_memory.csv,
ivf_pq_disk.csv and benchmarks/plots/ivf_pq.png.
"""

import os
import shutil
import sys
import time
from functools import partial

# Same BLAS rule as every bench: one thread, set before NumPy is imported (see EXPERIMENTS.md).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib.pyplot as plt
import numpy as np
from bench_hnsw import (
    DIM,
    QUICK,
    SEED,
    TEXT,
    K,
    dataset,
    line,
    performance_cores,
    pick,
)
from bench_ivf_sweep import MUTED, load_csv, plain_log_axis, style
from bench_lsh import ask
from bench_persistence import from_disk, prepare, timed
from common import CACHE_DIR, PLOTS_DIR, RESULTS_DIR

from vectorforge.evaluation import (
    GT_K,
    build_index,
    ground_truth,
    machine_info,
    recall_at_k,
    save_csv,
)
from vectorforge.indexes.flat import FlatIndex, store_distances
from vectorforge.indexes.hnsw import HNSWIndex
from vectorforge.indexes.ivf import IVFIndex, joined
from vectorforge.indexes.ivf_pq import IVFPQIndex
from vectorforge.indexes.lsh import LSHIndex
from vectorforge.indexes.pq import PQIndex
from vectorforge.topk import topk

N = 4_000 if QUICK else 100_000
CELLS, M = 64 if QUICK else 256, 16
KINDS = ["clustered", "random"]
QUERIES = {"clustered": 1_000, "random": 300}
NPROBES = {"clustered": [1, 2, 3, 4, 8, 16], "random": [16, 32, 64, 128, 256]}
if QUICK:
    NPROBES = {"clustered": [1, 2, 4], "random": [8, 32, 64]}
RERANKS = [0, 10, 50, 100, 500]
LAYOUT_NPROBES = [4, 16, 64] if QUICK else [4, 8, 16, 32, 64, 128, 256]  # on random data
TARGETS = {"clustered": [0.80, 0.90, 0.95], "random": [0.50, 0.70, 0.90]}
SHOWN = {"clustered": 4, "random": 32 if QUICK else 64}  # the nprobe of the table and plot of `rerank`
TURNS = 5  # of the indexes at equal recall
LOADS = 5 if QUICK else 20  # each gives one "first" query
FOLDER = CACHE_DIR.parent / "ivf_pq"
FAMILIES = {
    "ivf, float32": ("IVF, float32", "#257de0", "o"),
    "ivf, int8": ("IVF, int8", "#f47230", "s"),
    "ivfpq, int8": ("IVF-PQ, re-ranked with int8", "#00b894", "^"),
    "ivfpq, float32": ("IVF-PQ, re-ranked with float32", "#0b3266", "D"),
}
PARTS = {"vectors": ("vectors, codes, codebooks", "#1f66bd"), "links": ("cells, lists, graph, tables", "#84b9f3"),
         "ids": ("ids, lengths, id -> row dict", "#c4c9d0")}  # fmt: skip


# --- recall and time ---------------------------------------------------------------------------


def make(family):
    kind, storage = family.split(", ")
    if kind == "ivf":
        return IVFIndex(DIM, nlist=CELLS, storage=storage)
    return IVFPQIndex(DIM, nlist=CELLS, m=M, storage=storage)


def scanned(index, queries, nprobe):
    return float(index.cell_sizes[index.probe(queries, nprobe)].sum(axis=1).mean())


def sweep(kind):
    """For one dataset, the rows of ivf_pq.csv, ivf_pq_equal.csv and ivf_pq_layout.csv."""
    ds = dataset(kind, N)
    queries = ds.queries[: QUERIES[kind]]
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][: len(queries), :K]
    flat, rows = FlatIndex(DIM), []
    build_index(flat, ds)

    def add(family, index, nprobe, rerank, build_s, options):
        rows.append({"data": kind, "n": N, "index": family, "nprobe": nprobe, "rerank": rerank,
                     **ask(index, queries, true, **options), "build_s": build_s,
                     "scanned": scanned(index, queries, nprobe) if nprobe else N})  # fmt: skip

    add("flat", flat, 0, 0, 0.0, {})
    indexes = {family: make(family) for family in FAMILIES}
    build_s = {family: build_index(index, ds) for family, index in indexes.items()}
    for nprobe in NPROBES[kind]:
        for family, index in indexes.items():
            if family.startswith("ivf,"):
                add(family, index, nprobe, 0, build_s[family], {"nprobe": nprobe})
                continue
            for rerank in RERANKS:
                add(family, index, nprobe, rerank, build_s[family], {"nprobe": nprobe, "rerank": rerank})
    add("flat again", flat, 0, 0, 0.0, {})
    print(f"  {kind}: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows, equal_recall(kind, indexes, queries, true), layout(indexes, queries) if kind == "random" else []


def smallest_nprobe(index, queries, true, target, **options):
    """Recall can only grow with nprobe, so halving the range finds it. None if no nprobe is enough."""
    def recall(nprobe):
        return recall_at_k(index.search_batch(queries, K, nprobe=nprobe, n_threads=4, **options)[0], true, K)

    low, high = 1, CELLS
    if recall(high) < target:
        return None
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if recall(middle) >= target else (middle + 1, high)
    return low


def equal_recall(kind, indexes, queries, true):
    found = []
    for target in TARGETS[kind]:
        settings = []  # (family, options) that reach the target
        os.sched_setaffinity(0, performance_cores())  # finding them is not timed
        for family, index in indexes.items():
            for more in [{"rerank": r} for r in RERANKS[2:]] if family.startswith("ivfpq") else [{}]:
                nprobe = smallest_nprobe(index, queries, true, target, **more)
                if nprobe is not None:
                    settings.append((family, {"nprobe": nprobe, **more}))
        os.sched_setaffinity(0, performance_cores()[:1])
        times, ids = [[] for _ in settings], [[] for _ in settings]
        for turn in range(TURNS):
            for i, (family, options) in enumerate(settings):
                for query in queries[turn::TURNS]:  # others in every turn, or the cache would know them
                    ms, (one, _) = timed(partial(indexes[family].search, **options), query, K)
                    times[i].append(ms)
                    ids[i].append(one)
        order = np.concatenate([np.arange(len(queries))[turn::TURNS] for turn in range(TURNS)])
        for family, index in indexes.items():
            row = {"data": kind, "target": target, "index": family}
            mine = [i for i, (name, _) in enumerate(settings) if name == family]
            if not mine:
                found.append(row | dict.fromkeys(("nprobe", "rerank", "recall", "scanned", "ms")))
                continue
            best = min(mine, key=lambda i: np.mean(times[i]))
            options = settings[best][1]
            found.append(row | {
                "nprobe": options["nprobe"], "rerank": options.get("rerank"),
                "recall": recall_at_k(np.array(ids[best]), true[order], K),
                "scanned": scanned(index, queries, options["nprobe"]), "ms": float(np.mean(times[best])),
            })  # fmt: skip
    print(f"  {kind}, equal recall: after {time.perf_counter() - START:.0f} s", flush=True)
    return found


def layout(indexes, queries):
    """The rows of ivf_pq_layout.csv: the time by scanned vectors, with int8 vectors in both orders."""
    ivf, pq, rows = indexes["ivf, int8"], indexes["ivfpq, int8"], []
    store, lists = ivf._store, ivf._lists
    codes, sq_norms = store.data[lists.order], store.sq_norms[lists.order]

    def in_cell_order(query, nprobe):
        cells = ivf._probe(query[None], nprobe, lists)[0]
        ids = lists.rows(cells)
        d = store_distances(query[None], joined(codes, lists.offsets, cells),
                            joined(sq_norms, lists.offsets, cells), "l2", store.quantizer)[0]  # fmt: skip
        return ids[topk(d, K)[0]]

    for nprobe in LAYOUT_NPROBES:
        ways = {
            "ivf_ms": partial(ivf.search, k=K, nprobe=nprobe),
            "ivf_in_cell_order_ms": partial(in_cell_order, nprobe=nprobe),
            "ivfpq_ms": partial(pq.search, k=K, nprobe=nprobe),
        }
        times = {way: [timed(fn, query)[0] for query in queries[:100]] for way, fn in ways.items()}
        rows.append({"nprobe": nprobe, "scanned": scanned(ivf, queries[:100], nprobe), "rerank": pq.rerank}
                    | {way: float(np.mean(ms)) for way, ms in times.items()})  # fmt: skip
    print(f"  layout: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows


# --- memory ------------------------------------------------------------------------------------


def memory():
    """Bytes per vector of every index with its default settings, on clustered data."""
    ds, rows = dataset("clustered", N), []
    true = ground_truth(ds, GT_K, CACHE_DIR)[0][:, :K]
    small = {"nlist": CELLS}
    indexes = {
        "Flat, float32": FlatIndex(DIM), "Flat, int8": FlatIndex(DIM, storage="int8"), "PQ": PQIndex(DIM, m=M),
        "IVF, float32": IVFIndex(DIM, **small), "IVF, int8": IVFIndex(DIM, **small, storage="int8"),
        "IVF-PQ, none": IVFPQIndex(DIM, **small, storage="none"), "IVF-PQ, int8": IVFPQIndex(DIM, **small),
        "IVF-PQ, float32": IVFPQIndex(DIM, **small, storage="float32"),
        "HNSW, float32": HNSWIndex(DIM), "HNSW, int8": HNSWIndex(DIM, storage="int8"), "LSH": LSHIndex(DIM),
    }  # fmt: skip
    for name, index in indexes.items():
        build_s, store = build_index(index, ds), index._store
        meaning = 0 if store.quantizer is None else store.quantizer.nbytes
        vectors, ids = store.data.nbytes + meaning, store.nbytes - store.data.nbytes - meaning
        if isinstance(index, IVFPQIndex):
            vectors += index._codes.nbytes + index._code_sq_norms.nbytes + index._quantizer.nbytes
        found = index.search_batch(ds.queries, K)[0]
        rows.append({"index": name, "n": N, "vectors": vectors / N, "ids": ids / N,
                     "links": (index.nbytes - vectors - ids) / N, "all": index.nbytes / N,
                     "recall": recall_at_k(found, true, K), "build_s": build_s})  # fmt: skip
    print(f"  memory: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows


# --- re-ranking from the disk --------------------------------------------------------------------


def mapped_bytes(index):
    """Bytes of the arrays that are files, not memory. The rest of index.nbytes is in RAM."""
    total = 0
    for holder in (index, index._store):
        for array in vars(holder).values():
            owner = array
            while isinstance(owner, np.ndarray) and not isinstance(owner, np.memmap):
                owner = owner.base
            total += array.nbytes if isinstance(owner, np.memmap) else 0
    return total


def disk():
    """The rows of ivf_pq_disk.csv: vectors in RAM or on the disk, files cold or warm."""
    ds, rows = dataset("clustered", N), []
    for storage in ("int8", "float32"):
        index = make(f"ivfpq, {storage}")
        index.nprobe = SHOWN["clustered"]
        build_index(index, ds)
        shutil.rmtree(FOLDER, ignore_errors=True)
        index.save(FOLDER)
        expected = index.search_batch(ds.queries, K)[0]
        for where, state in (("RAM", "cold"), ("RAM", "warm"), ("disk", "cold"), ("disk", "warm")):
            load = partial(IVFPQIndex.load, FOLDER, mmap=where == "disk")
            loads, firsts, read = [], [], []
            for query, want in zip(ds.queries[:LOADS], expected, strict=False):
                index = None  # the files stay in memory as long as something has them mapped
                prepare(FOLDER, state)
                ms, index = timed(load)
                loads.append(ms)
                before = from_disk()
                ms, (ids, _) = timed(index.search, query, K)
                firsts.append(ms)
                read.append(from_disk() - before)
                assert np.array_equal(ids, want)
            on_disk = mapped_bytes(index)
            index.search_batch(ds.queries, K)
            later = [timed(index.search, query, K)[0] for query in ds.queries]
            rows.append({"storage": storage, "where": where, "files": state, "n": N, "rerank": index.rerank,
                         "ram_mb": (index.nbytes - on_disk) / 1e6, "disk_mb": on_disk / 1e6,
                         "load_ms": float(np.median(loads)), "first_ms": float(np.median(firsts)),
                         "first_p95_ms": float(np.percentile(firsts, 95)), "later_ms": float(np.median(later)),
                         "first_read_mb": float(np.median(read))})  # fmt: skip
    index = None
    shutil.rmtree(FOLDER)
    print(f"  disk: after {time.perf_counter() - START:.0f} s", flush=True)
    return rows


def run():
    os.sched_setaffinity(0, performance_cores()[:1])
    small = dataset("clustered", 1_000)
    for family in FAMILIES:  # compile everything
        index = make(family)
        index.build(np.arange(1_000), small.vectors)
        index.search_batch(small.queries[:20], K)
        index.search(small.queries[0], K)
    parts = zip(*(sweep(kind) for kind in KINDS), strict=True)
    return *([r for rows in part for r in rows] for part in parts), memory(), disk()


# --- reporting ---------------------------------------------------------------------------------


def cell(value, form):
    return "-" if value is None else format(value, form)


def report(rows, equal, layouts, sizes, disks):
    for kind in KINDS:
        nprobe, flat = SHOWN[kind], [pick(rows, data=kind, index=name)[0] for name in ("flat", "flat again")]
        print(f"\n{kind}, {N:,} vectors, nprobe {nprobe} (brute force: {flat[0]['mean_ms']:.2f} ms before, "
              f"{flat[1]['mean_ms']:.2f} after)\n| index | rerank | recall@10, with int8 | with float32 | ms, with "
              "int8 | with float32 |\n|---|---:|---:|---:|---:|---:|")  # fmt: skip
        for name in ("ivf", "ivfpq"):
            for rerank in RERANKS if name == "ivfpq" else [0]:
                a, b = (pick(rows, data=kind, index=f"{name}, {s}", nprobe=nprobe, rerank=rerank)[0]
                        for s in ("int8", "float32"))  # fmt: skip
                print(f"| {'IVF' if name == 'ivf' else 'IVF-PQ'} | {rerank if name == 'ivfpq' else '-'} | {a['recall']:.3f} | "
                      f"{b['recall']:.3f} | {a['mean_ms']:.3f} | {b['mean_ms']:.3f} |")  # fmt: skip
        print(f"\n{kind}, every nprobe, rerank = {RERANKS[-1]}\n| nprobe | vectors scanned | "
              + " | ".join(f"{name}: recall | ms" for name, _, _ in FAMILIES.values())
              + " |\n|---:|---:|" + "---:|" * 8)  # fmt: skip
        for nprobe in NPROBES[kind]:
            some = [pick(rows, data=kind, index=f, nprobe=nprobe)[-1] for f in FAMILIES]
            print(f"| {nprobe} | {some[0]['scanned']:,.0f} | "
                  + " | ".join(f"{r['recall']:.3f} | {r['mean_ms']:.3f}" for r in some) + " |")  # fmt: skip
    print("\nEqual recall: the fastest setting that reaches it\n| data | recall@10 at least | index | nprobe | rerank | "
          "recall | vectors scanned | ms | against IVF, int8 |\n|---|---:|---|" + "---:|" * 6)  # fmt: skip
    for r in equal:
        base = pick(equal, data=r["data"], target=r["target"], index="ivf, int8")[0]["ms"]
        ratio = None if r["ms"] is None or base is None else r["ms"] / base
        rerank = r["rerank"] if r["index"].startswith("ivfpq") else None
        print(f"| {r['data']} | {r['target']} | {FAMILIES[r['index']][0]} | {cell(r['nprobe'], 'd')} | {cell(rerank, 'd')} | "
              f"{cell(r['recall'], '.3f')} | {cell(r['scanned'], ',.0f')} | {cell(r['ms'], '.3f')} | "
              f"{cell(ratio, '.2f')}{'' if ratio is None else 'x'} |")  # fmt: skip
    print(f"\nms by scanned vectors, random data, rerank = {layouts[0]['rerank']}\n| nprobe | vectors scanned | IVF, int8 | the "
          "same in cell order (not an index of ours) | IVF-PQ |\n|---:|---:|---:|---:|---:|")  # fmt: skip
    for r in layouts:
        print(f"| {r['nprobe']} | {r['scanned']:,.0f} | {r['ivf_ms']:.3f} | {r['ivf_in_cell_order_ms']:.3f} | "
              f"{r['ivfpq_ms']:.3f} |")  # fmt: skip
    print("\nBytes per vector, clustered, default settings\n| index | vectors, codes, codebooks | cells, lists, graph, "
          "tables | ids, lengths, dict | all | recall@10 | build s |\n|---|" + "---:|" * 6)  # fmt: skip
    for r in sizes:
        print(f"| {r['index']} | {r['vectors']:.1f} | {r['links']:.1f} | {r['ids']:.1f} | {r['all']:.1f} | "
              f"{r['recall']:.3f} | {r['build_s']:.1f} |")  # fmt: skip
    print(f"\nWhere the vectors for re-ranking are, clustered, nprobe {SHOWN['clustered']}, rerank {disks[0]['rerank']}\n| vectors | "
          "in | files | RAM, MB | disk, MB | load, ms | first query, ms | its 95th percentile | read from disk by it, MB | "
          "later queries, ms |\n|---|---|---|" + "---:|" * 7)  # fmt: skip
    for r in disks:
        print(f"| {r['storage']} | {r['where']} | {r['files']} | {r['ram_mb']:.2f} | {r['disk_mb']:.2f} | {r['load_ms']:.1f} | "
              f"{r['first_ms']:.2f} | {r['first_p95_ms']:.2f} | {r['first_read_mb']:.2f} | {r['later_ms']:.3f} |")  # fmt: skip


def plot(rows, layouts, sizes, disks, path, machine):
    fig, ((again, speed), (bytes_ax, where)) = plt.subplots(2, 2, figsize=(12.5, 9.8))
    places = range(len(RERANKS))
    for kind, dashes in (("clustered", "-"), ("random", "--")):
        for storage, color, marker in (("float32", "#257de0", "o"), ("int8", "#f47230", "s")):
            some = pick(rows, data=kind, index=f"ivfpq, {storage}", nprobe=SHOWN[kind])
            again.plot(places, [r["recall"] for r in some],
                       **line(color, marker, f"{kind}, {storage}") | {"linestyle": dashes})  # fmt: skip
    again.set_xticks(places, [str(r) for r in RERANKS])
    again.set(ylim=(-0.03, 1.22), yticks=[0, 0.2, 0.4, 0.6, 0.8, 1])
    again.set_xlabel("rerank: candidates scored again (steps are not to scale)", color=TEXT)
    again.set_ylabel("recall@10", color=TEXT)
    again.set_title(f"IVF-PQ, re-ranked with float32 or int8 (nprobe {SHOWN['clustered']} on clustered, "
                    f"{SHOWN['random']} on random data)", fontsize=10, color=TEXT)  # fmt: skip
    for family, (name, color, marker) in FAMILIES.items():
        if family == "ivfpq, float32":
            continue  # nearly the same line as with int8
        some = [r for kind in KINDS for r in pick(rows, data=kind, index=family)
                if r["rerank"] == (RERANKS[-1] if family.startswith("ivfpq") else 0)]  # fmt: skip
        some.sort(key=lambda r: r["scanned"])
        speed.plot([r["scanned"] for r in some], [r["mean_ms"] for r in some], **line(color, marker, name))
    speed.plot([r["scanned"] for r in layouts], [r["ivf_in_cell_order_ms"] for r in layouts],
               **line("#f47230", "s", "IVF, int8, if it were in cell order") | {"linestyle": "--"})  # fmt: skip
    speed.set(xscale="log", yscale="log")
    low, high = speed.get_ylim()
    speed.set_ylim(low, high * (high / low) ** 0.25)  # room for the legend
    plain_log_axis(speed.xaxis, lambda v: f"{v:,.0f}")
    plain_log_axis(speed.yaxis, lambda v: f"{v:g}")
    speed.set_xlabel("vectors scanned per query (log)", color=TEXT)
    speed.set_ylabel("ms per query (log)", color=TEXT)
    speed.set_title(f"time by scanned vectors, both datasets, rerank = {RERANKS[-1]}", fontsize=10, color=TEXT)
    names, left = [r["index"] for r in sizes], np.zeros(len(sizes))
    for part, (label, color) in PARTS.items():
        widths = np.array([r[part] for r in sizes])
        bytes_ax.barh(names, widths, left=left, color=color, label=label, height=0.62, edgecolor="white", linewidth=1)
        left += widths
    for i, r in enumerate(sizes):
        bytes_ax.text(left[i] + 8, i, f"{r['all']:.0f}", va="center", fontsize=8, color=TEXT)
    bytes_ax.set_ylim(len(sizes) - 0.4, -2.1)  # the first on top, below the legend
    bytes_ax.set_xlim(0, left.max() * 1.1)
    bytes_ax.set_xlabel("bytes per vector", color=TEXT)
    bytes_ax.set_title("memory of every index, clustered data, default settings", fontsize=10, color=TEXT)
    spots = [("RAM", "warm"), ("disk", "warm"), ("disk", "cold")]
    for storage, color, marker in (("float32", "#257de0", "o"), ("int8", "#f47230", "s")):
        some = [pick(disks, storage=storage, where=w, files=s)[0] for w, s in spots]
        shift = -0.08 if storage == "float32" else 0.08
        where.plot([i + shift for i in range(3)], [r["first_ms"] for r in some],
                   **line(color, marker, f"{storage}, first query after a load") | {"linestyle": ""})  # fmt: skip
        where.plot([i + shift for i in range(3)], [r["later_ms"] for r in some],
                   **line(color, marker, f"{storage}, later queries")
                   | {"linestyle": "", "markerfacecolor": "white", "markeredgecolor": color, "markeredgewidth": 1.4})  # fmt: skip
        for i, r in enumerate(some):
            where.annotate(f"{r['first_ms']:.2g}", (i + shift, r["first_ms"]), textcoords="offset points",
                           xytext=(-8 if shift < 0 else 8, 0), ha="right" if shift < 0 else "left", va="center",
                           fontsize=8, color=TEXT)  # fmt: skip
    where.set_yscale("log")
    low, high = where.get_ylim()
    where.set_ylim(low, high * (high / low) ** 0.3)
    where.set_xlim(-0.5, 2.5)
    where.set_xticks(range(3), ["in RAM", "on disk, files warm", "on disk, files cold"])
    plain_log_axis(where.yaxis, lambda v: f"{v:g}")
    where.set_ylabel("ms per query (log)", color=TEXT)
    where.set_title(f"vectors for re-ranking in RAM or on disk, rerank = {disks[0]['rerank']}", fontsize=10, color=TEXT)
    for ax in (again, speed, bytes_ax, where):
        style(ax)
        columns = {again: 2, speed: 1, bytes_ax: 3, where: 2}[ax]
        place = "upper left" if ax is speed else "upper center"
        ax.legend(fontsize=8, ncols=columns, loc=place, frameon=False, labelcolor=TEXT, columnspacing=1.2)
    fig.suptitle("IVF-PQ with re-ranking, against IVF", color=TEXT)
    fig.text(0.5, 0.005, f"N = {N:,}, D = {DIM}, l2, k = {K}, {CELLS} cells, m = {M}, one seed ({SEED}), 1 thread.\n"
             f"Machine: {machine}", ha="center", fontsize=8, color=MUTED)  # fmt: skip
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    results, plots = (CACHE_DIR.parent / "quick",) * 2 if QUICK else (RESULTS_DIR, PLOTS_DIR)
    names = ("ivf_pq", "ivf_pq_equal", "ivf_pq_layout", "ivf_pq_memory", "ivf_pq_disk")
    files = [results / f"{name}.csv" for name in names]
    machine = machine_info()
    if "--replot" not in sys.argv[1:]:
        print(f"Machine: {machine}")
        for found, file in zip(run(), files, strict=True):
            save_csv(found, file)
        print(f"\nTotal {time.perf_counter() - START:.0f} s")
    rows, equal, layouts, sizes, disks = (load_csv(file) for file in files)  # report what was saved
    report(rows, equal, layouts, sizes, disks)
    plot(rows, layouts, sizes, disks, plots / "ivf_pq.png", machine)
    print(f"\nTables from {', '.join(f.name for f in files)} in {results}, and ivf_pq.png in {plots}")


START = time.perf_counter()
if __name__ == "__main__":
    main()
