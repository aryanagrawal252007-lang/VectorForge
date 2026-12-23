"""Helpers shared by the bench_*.py scripts (until step 11's evaluation harness replaces them)."""

import csv
import os
import platform
import time
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
PLOTS_DIR = BENCH_DIR / "plots"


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


def time_ms(fn, *args, repeats: int) -> list[float]:
    """Run fn(*args) once to warm up, then `repeats` times; return each run's time in ms."""
    fn(*args)  # warm-up: the first call pays one-off costs (allocation, cold caches)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - start) * 1e3)
    return times


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
