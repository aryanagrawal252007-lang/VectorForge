"""Folders shared by the bench_*.py scripts.

The measuring itself (ground truth, recall, latency, CSV rows, machine info) lives in
vectorforge/evaluation.py, so tests and the CLI can use it too.
"""

from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
PLOTS_DIR = BENCH_DIR / "plots"
# Ground truth is expensive (minutes at 1M) and deterministic: computed once, kept here.
# The repo's .gitignore excludes .cache/, so it is never committed.
CACHE_DIR = BENCH_DIR.parent / ".cache" / "ground_truth"
