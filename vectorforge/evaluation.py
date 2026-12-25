"""Evaluation harness: ground truth, Recall@K, latency, and one result row per experiment.

Every benchmark measures every index through these functions, so numbers from different
steps are comparable: same ground truth, same recall definition, same timing method, same
CSV columns (ROW_FIELDS).

Indexes are built with ids = row numbers 0..N-1, so an index's ids and ground-truth rows
can be compared directly.
"""

import csv
import hashlib
import os
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from vectorforge.datasets import Dataset
from vectorforge.indexes.base import MISSING_ID, Index
from vectorforge.metrics import distance

GT_K = 100  # ground truth keeps 100 neighbours per query: enough for recall@1, @10 and @100
RECALL_KS = (1, 10, 100)
_CHUNK_BYTES = 256 * 2**20  # working memory per chunk of queries (as in FlatIndex)

# Columns of every results CSV from here on (step 38's runner uses the same schema).
ROW_FIELDS = (
    "index", "params", "dataset", "n", "dim", "metric", "k", "n_queries",
    "recall@1", "recall@10", "recall@100",
    "mean_ms", "p95_ms", "qps", "batch_qps", "build_s", "memory_mb", "speedup",
)  # fmt: skip


# --- ground truth ------------------------------------------------------------------------


def fingerprint(ds: Dataset, k: int) -> str:
    """Cache key: SHA-256 of the data itself, plus the metric and k.

    Hashing the bytes (not a name like "clustered-seed0") means any change to the vectors or
    queries, even one caused by editing a generator, gives a new key: a cached answer can
    never be served for different data. About 50 ms for 100K x 128.
    """
    h = hashlib.sha256()
    header = f"{ds.metric}|{k}|{ds.vectors.shape}|{ds.queries.shape}"
    h.update(header.encode())
    h.update(memoryview(ds.vectors))  # the raw float32 bytes, no copy
    h.update(memoryview(ds.queries))
    return h.hexdigest()[:16]


def ground_truth(
    ds: Dataset, k: int = GT_K, cache_dir: str | Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The exact k nearest rows of each query: ids (Q, k') int64 and distances (Q, k').

    k' = min(k, N). Computed the slow, obviously correct way: the full distance matrix from
    metrics.distance, then a full stable sort (ties: lower row first). It deliberately does
    not use FlatIndex or topk, so "FlatIndex recall = 1.0" is a check against an independent
    implementation. O(QND + QN log N); with cache_dir set it is computed once per dataset and
    then loaded from cache_dir/gt-<fingerprint>.npz.
    """
    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"gt-{fingerprint(ds, k)}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                return cached["ids"], cached["dists"]

    k_eff = min(k, ds.n)
    chunk = max(1, _CHUNK_BYTES // (12 * ds.n))  # (chunk, N) float32 dists + int64 order
    ids = np.empty((ds.n_queries, k_eff), dtype=np.int64)
    dists = np.empty((ds.n_queries, k_eff), dtype=np.float32)
    for start in range(0, ds.n_queries, chunk):
        d = distance(ds.queries[start : start + chunk], ds.vectors, ds.metric)
        order = np.argsort(d, axis=1, kind="stable")[:, :k_eff]
        ids[start : start + chunk] = order
        dists[start : start + chunk] = np.take_along_axis(d, order, axis=1)

    if path is not None:
        # Write to a temporary name, then rename: a run interrupted mid-write (Ctrl-C) must
        # not leave a truncated file that the next run would trust. os.replace is atomic.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, ids=ids, dists=dists)
        os.replace(tmp, path)
    return ids, dists


# --- quality -----------------------------------------------------------------------------


def recall_at_k(found: np.ndarray, true: np.ndarray, k: int) -> float:
    """Mean over queries of: how many of the true top-k ids are in found[:, :k], / k.

    Example: true {4, 7, 1}, found {4, 1, 9} -> 2/3. Order inside the top k does not matter.
    Padding (-1) is never a hit. When N < k the ground truth holds only N ids per query, so
    the denominator is N, not k. Counting true ids (not found ids) means an index that
    returns the same id twice cannot score above 1. O(Q k^2) via one broadcast comparison.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    found = np.asarray(found)[:, :k]
    true = np.asarray(true)[:, :k]
    if len(found) != len(true) or len(true) == 0:
        raise ValueError(f"need the same, non-zero number of queries: {found.shape}, {true.shape}")
    # (Q, k_true, 1) == (Q, 1, k_found) -> (Q, k_true, k_found): is true id j among found?
    is_found = (true[:, :, None] == found[:, None, :]).any(axis=2) & (true != MISSING_ID)
    n_true = np.maximum((true != MISSING_ID).sum(axis=1), 1)
    return float(np.mean(is_found.sum(axis=1) / n_true))


# --- speed -------------------------------------------------------------------------------


def latency_stats(times_ms: Sequence[float]) -> dict[str, float]:
    """Mean, p95 and queries per second of per-query latencies (in ms).

    p95: 95% of queries were faster. Example: 90 queries at 1 ms and 10 at 10 ms give mean
    1.9 ms but p95 10 ms; the mean hides that one query in ten is 10x slower.
    """
    times = np.asarray(times_ms, dtype=np.float64)
    if times.size == 0:
        raise ValueError("no latencies to summarise")
    mean = float(times.mean())
    return {"mean_ms": mean, "p95_ms": float(np.percentile(times, 95)), "qps": 1e3 / mean}


def time_ms(fn: Callable, *args, repeats: int) -> list[float]:
    """Run fn(*args) once to warm up, then `repeats` times; return each run's time in ms.

    time.perf_counter: a high-resolution clock that only moves forward. time.time() can jump
    when the system clock is adjusted; time.process_time() misses time spent waiting.
    """
    fn(*args)  # warm-up: the first call pays one-off costs (allocation, cold caches)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - start) * 1e3)
    return times


def time_queries(index: Index, queries: np.ndarray, k: int) -> list[float]:
    """Latency of each query searched on its own (what one user waits), in ms."""
    if len(queries) == 0:
        return []
    index.search(queries[0], k)  # warm-up
    times = []
    for q in queries:
        start = time.perf_counter()
        index.search(q, k)
        times.append((time.perf_counter() - start) * 1e3)
    return times


# --- one experiment = one row ------------------------------------------------------------


def build_index(index: Index, ds: Dataset) -> float:
    """Build `index` on ds with ids = row numbers 0..N-1; return the build time in seconds."""
    start = time.perf_counter()
    index.build(np.arange(ds.n), ds.vectors)
    return time.perf_counter() - start


def evaluate(
    name: str,
    index: Index,
    ds: Dataset,
    *,
    k: int = 10,
    params: dict | None = None,
    cache_dir: str | Path | None = None,
    batch_repeats: int = 3,
) -> dict:
    """Build `index` on ds (ids = row numbers) and measure it: one row with ROW_FIELDS."""
    build_s = build_index(index, ds)
    return measure(
        name, index, ds, build_s=build_s, k=k, params=params,
        cache_dir=cache_dir, batch_repeats=batch_repeats,
    )  # fmt: skip


def measure(
    name: str,
    index: Index,
    ds: Dataset,
    *,
    build_s: float,
    k: int = 10,
    params: dict | None = None,
    cache_dir: str | Path | None = None,
    batch_repeats: int = 3,
) -> dict:
    """Measure an index already built on ds by build_index: one row with ROW_FIELDS.

    Separate from building so a sweep over a search-time setting (IVF's nprobe) trains
    once and measures many times; build_s is the time of that one build.
    Each recall@K comes from its own search with that K (untimed): an approximate index
    searched for 100 neighbours may explore more, so its first 10 would flatter recall@10.
    Latency is measured with k, one query at a time; batch_qps with one search_batch call.
    `speedup` is filled in by add_speedup once the brute-force row exists.
    """
    true_ids, _ = ground_truth(ds, GT_K, cache_dir)
    recalls = {
        f"recall@{rk}": recall_at_k(index.search_batch(ds.queries, rk)[0], true_ids, rk)
        for rk in RECALL_KS
    }
    single = latency_stats(time_queries(index, ds.queries, k))
    batch_ms = np.mean(time_ms(index.search_batch, ds.queries, k, repeats=batch_repeats))

    row = {
        "index": name,
        "params": ";".join(f"{key}={value}" for key, value in (params or {}).items()),
        "dataset": ds.name, "n": ds.n, "dim": ds.dim, "metric": ds.metric,
        "k": k, "n_queries": ds.n_queries,
        **recalls,
        **single,
        "batch_qps": ds.n_queries / (batch_ms / 1e3),
        "build_s": build_s,
        "memory_mb": index.nbytes / 1e6,
        "speedup": float("nan"),
    }  # fmt: skip
    assert tuple(row) == ROW_FIELDS
    return row


def add_speedup(rows: list[dict], baseline: str = "flat") -> list[dict]:
    """Fill `speedup` = baseline mean latency / this row's, matching dataset, metric and k.

    Speedup is only meaningful next to recall: "20x at recall@10 = 0.95".
    """
    base = {
        (r["dataset"], r["metric"], r["k"]): r["mean_ms"] for r in rows if r["index"] == baseline
    }
    for r in rows:
        ref = base.get((r["dataset"], r["metric"], r["k"]))
        r["speedup"] = ref / r["mean_ms"] if ref is not None else float("nan")
    return rows


# --- reporting ---------------------------------------------------------------------------


def machine_info() -> str:
    """CPU, core count, Python, NumPy and BLAS: what a reader needs to compare numbers."""
    cpu = platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass  # not Linux: keep the architecture name
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    threads = os.environ.get("OPENBLAS_NUM_THREADS", "default (all cores)")
    return (
        f"{cpu}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}, "
        f"NumPy {np.__version__}, {blas.get('name')} {blas.get('version')} (threads: {threads})"
    )


def save_csv(rows: list[dict], path: str | Path) -> None:
    """Write rows (dicts with the same keys) to a CSV file, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

