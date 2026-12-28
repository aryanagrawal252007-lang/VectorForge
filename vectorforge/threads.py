"""Splitting a job over several threads, when its parts do not depend on each other.

Threads and not processes: they share the index, while every process would need its own copy or
shared memory, and queries and results would have to be sent back and forth.

Only one thread at a time can run Python code (the GIL, Python's global lock). So this helps just
as much as the work happens in calls that give the lock back: NumPy does in its large operations,
and compiled code does if it was compiled with nogil=True.

OpenBLAS, which NumPy uses for matrix multiplies, starts threads of its own. Together they are more
threads than cores, so set OPENBLAS_NUM_THREADS=1 before Python starts when using n_threads > 1
(EXPERIMENTS.md, E12).
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def check_threads(n_threads: object) -> int:
    if (
        isinstance(n_threads, bool)
        or not isinstance(n_threads, int | np.integer)
        or n_threads < 1
    ):
        raise ValueError(f"n_threads must be a positive integer, got {n_threads!r}")
    return int(n_threads)


def run_chunks(work: Callable[[int, int], None], n: int, size: int, n_threads: int = 1) -> None:
    """Call work(start, stop) for the items 0..n in chunks of `size`, on up to n_threads threads.

    Example: n = 10, size = 4 gives work(0, 4), work(4, 8), work(8, 10).

    `size` must not depend on n_threads. A matrix multiply of another shape can round the last
    digit differently, so this is what makes the results the same for every number of threads.

    `work` returns nothing: it writes its results to the places start..stop of arrays made before.
    No two chunks write to the same place, so they need no lock and can finish in any order.

    An idle thread takes the next chunk, so a slow core simply does fewer of them. If a chunk
    raises, the chunks that have not started are dropped and the error is raised here.
    """
    n_threads = check_threads(n_threads)
    starts = range(0, n, size)
    stops = [min(start + size, n) for start in starts]
    if n_threads == 1 or len(starts) <= 1:  # nothing to share: save the ~0.1 ms for a pool
        for start, stop in zip(starts, stops, strict=True):
            work(start, stop)
        return
    with ThreadPoolExecutor(min(n_threads, len(starts))) as pool:
        for _ in pool.map(work, starts, stops):
            pass  # asking for the (empty) result is what raises an error from the chunk
