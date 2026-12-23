"""Top-K selection: the K smallest scores, in order, without sorting all of them."""

import numpy as np
from numpy.typing import ArrayLike

# For ONE row of at most this many scores, one stable full sort is faster than the
# argpartition path, whose ~12 small NumPy calls cost ~40 us per call even for tiny inputs.
# Measured crossover: stable argsort 27 us vs 50 us at N = 1000, 86 us vs 51 us at N = 2000.
# Only for a single row: in a batch that fixed cost is shared by all rows, so partitioning
# wins from 2-3 rows on (100 rows of 1000: 9 us/row vs 67 us/row). See EXPERIMENTS.md E1, E2.
_SMALL_N = 1024


def topk(scores: ArrayLike, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and values of the k smallest scores, sorted ascending (smaller = better).

    Shapes: scores (N,) -> results (k',); scores (Q, N) -> results (Q, k'); k' = min(k, N).
    Ties go to the lower index, which is exactly what a stable full sort returns, so the
    answer never depends on NumPy internals: brute-force ground truth must be repeatable.

    How: np.argpartition (introselect, O(N)) moves the k smallest to the front, in no
    guaranteed order; rows where a tied value was cut off get the lowest tied indices
    instead; then only those k are sorted (O(k log k)). Per row O(N + k log k), against
    O(N log N) for a full sort. Memory: argpartition returns an int64 index for every
    score, so a (Q, N) batch needs Q x N x 8 bytes on top of the scores.
    A single small row (N <= _SMALL_N) skips all that and uses one stable full sort: same
    answer, less fixed overhead (a hybrid algorithm, like a sort that switches method on small
    inputs). Batches always partition: their fixed overhead is shared by all rows.
    Scores must not contain NaN (the store and the metrics never produce it).
    """
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    scores = np.asarray(scores)
    if scores.ndim not in (1, 2):
        raise ValueError(f"scores must have shape (N,) or (Q, N), got {scores.shape}")
    rows = scores.reshape(1, -1) if scores.ndim == 1 else scores  # one query = batch of 1
    n = rows.shape[1]
    k = min(int(k), n)

    if k == 0:
        idx = np.empty((rows.shape[0], 0), dtype=np.int64)
    elif k == n or (len(rows) == 1 and n <= _SMALL_N):  # a stable sort IS the answer
        idx = np.argsort(rows, axis=1, kind="stable")[:, :k]
    else:
        idx = np.argpartition(rows, k - 1, axis=1)[:, :k]  # the k smallest, unordered
        _repair_boundary_ties(rows, idx)
        vals = np.take_along_axis(rows, idx, axis=1)
        order = np.lexsort((idx, vals), axis=1)  # sort by value; equal values by index
        idx = np.take_along_axis(idx, order, axis=1)

    idx = idx.astype(np.int64, copy=False)
    vals = np.take_along_axis(rows, idx, axis=1)
    if scores.ndim == 1:
        return idx[0], vals[0]
    return idx, vals


def _repair_boundary_ties(rows: np.ndarray, idx: np.ndarray) -> None:
    """Give tied scores at the cut-off to the lowest indices, changing `idx` in place.

    After argpartition, idx[:, -1] points at the k-th smallest value (the boundary).
    Everything strictly smaller is always kept. If the boundary value occurs more often
    in the row than among the kept k, argpartition had to drop some tied indices and may
    have kept higher ones; only those rows (usually none) are rebuilt. O(N) per row.
    """
    k = idx.shape[1]
    boundary = np.take_along_axis(rows, idx[:, -1:], axis=1)  # (Q, 1)
    ties_in_row = np.count_nonzero(rows == boundary, axis=1)
    ties_kept = np.count_nonzero(np.take_along_axis(rows, idx, axis=1) == boundary, axis=1)
    for r in np.flatnonzero(ties_in_row > ties_kept):
        b = boundary[r, 0]
        below = idx[r][rows[r, idx[r]] < b]  # strictly smaller: these always stay
        tied = np.flatnonzero(rows[r] == b)[: k - len(below)]  # lowest tied indices
        idx[r] = np.concatenate((below, tied))
