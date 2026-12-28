"""k-means clustering from scratch: (greedy) k-means++ seeding, then Lloyd iterations.

Used by IVF (step 13: its cells) and Product Quantization (step 26: its codebooks).

Goal: k centroids with small inertia = sum over points of ||x - centroid of x's cluster||^2.
Lloyd repeats two steps, and neither can increase inertia:
  assign  every point joins its nearest centroid (its own term can only shrink)
  update  every centroid moves to the mean of its points (the mean minimises the sum of
          squared distances: d/dc sum (x - c)^2 = -2 sum (x - c) = 0 at c = mean)
So it always stops, but at a local minimum that depends on the start: hence k-means++, and
by default its greedy variant (see kmeans_plusplus).

k-means minimises squared Euclidean distance, so it works in L2. For cosine, run it on unit
vectors (IVF does this in step 13).

Complexity, N points (or a training sample of m), k centroids, D dimensions:
    k-means++ seeding   O(NkD x trials): k passes; greedy scores 2 + ln k candidates per pass
    one iteration       O(NkD) assign (one BLAS multiply per chunk) + O(N log N + ND) update
    memory              (chunk x k) distances per thread + k x D centroids + O(N) labels

Threads: only the assignment is split over them. Each chunk writes the labels and distances of its
own rows, and nothing is added up inside a thread. The sums (inertia, new centroids) are made
afterwards by one thread, always in the same order. That matters because float sums depend on the
order: (1e8 + 1) - 1e8 is 0 in float32, and (1e8 - 1e8) + 1 is 1.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from vectorforge.metrics import squared_euclidean, squared_norms
from vectorforge.threads import check_threads, run_chunks

INITS = ("greedy-k-means++", "k-means++", "random")
# Rows per chunk in `assign`: 100K x 316 takes 110 ms in chunks of 2,048 and 197 ms in one piece,
# which does not fit into the processor's cache. Fewer if their distances need too much memory.
CHUNK_ROWS = 2048
_CHUNK_BYTES = 64 * 2**20  # (chunk, k) float32 distances, per thread


@dataclass
class KMeansResult:
    centroids: np.ndarray  # (k, D) float32
    labels: np.ndarray  # (N,) int64: nearest centroid of every input point
    inertia: float  # sum of squared distances of all N points to their centroid
    n_iter: int  # Lloyd iterations run (each = one update + one assignment)
    converged: bool  # stopped because nothing improved, not because max_iter ran out
    inertia_history: list[float]  # training-set inertia after every assignment, first one included


def _as_data(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError(f"X must have shape (N, D) with N >= 1, got {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinity")
    return X


def assign(
    X: ArrayLike, centroids: ArrayLike, n_threads: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centroid of every row: labels (N,) int64 and squared distances (N,) float32.

    The (N, k) distance matrix is never built whole (1M x 1024 floats = 4 GB): rows go in
    chunks, shared by n_threads threads. Ties go to the lower centroid index (argmin returns the
    first).
    """
    X = np.asarray(X, dtype=np.float32)
    centroids = np.asarray(centroids, dtype=np.float32)
    c_sq = squared_norms(centroids)  # computed once, reused by every chunk
    labels = np.empty(len(X), dtype=np.int64)
    sq_dists = np.empty(len(X), dtype=np.float32)

    def assign_chunk(start: int, stop: int) -> None:
        d = squared_euclidean(X[start:stop], centroids, x_sq_norms=c_sq)
        best = d.argmin(axis=1)
        labels[start:stop] = best
        sq_dists[start:stop] = np.take_along_axis(d, best[:, None], axis=1)[:, 0]

    run_chunks(assign_chunk, len(X), chunk_rows(len(centroids)), n_threads)
    return labels, sq_dists


def chunk_rows(k: int) -> int:
    """Rows to compare with k centroids at a time."""
    return min(CHUNK_ROWS, max(1, _CHUNK_BYTES // (4 * k)))


def random_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k distinct points chosen uniformly: the simple start that k-means++ improves on."""
    return X[rng.choice(len(X), size=k, replace=False)].copy()


def greedy_trials(k: int) -> int:
    """Candidates per step for greedy k-means++: 2 + ln k (scikit-learn's choice)."""
    return 2 + int(math.log(k))


def kmeans_plusplus(
    X: np.ndarray, k: int, rng: np.random.Generator, n_trials: int = 1
) -> np.ndarray:
    """k-means++ (D^2 seeding, Arthur & Vassilvitskii 2007).

    First centroid: a uniformly random point. Each next one: a random point chosen with
    probability proportional to D(x)^2, its squared distance to the nearest centroid so far.
    Far-away points are likely picks, so seeds spread over the clusters; the expected
    inertia is within O(log k) of the optimum.

    n_trials > 1 is greedy k-means++: draw n_trials candidates that way and keep the one that
    lowers the total D^2 the most. A candidate inside an already-seeded cluster barely lowers
    it, so it loses. Measured: plain k-means++ left 3 of 200 runs on three 2-D blobs stuck
    with two centroids in one blob, and its seeds covered ~79 of 100 clusters in 128-D;
    greedy: 0 of 200, ~97 of 100. All candidates are scored with one (n_trials, N) distance
    computation (one BLAS call that reads X once), so 7 trials cost ~3x one trial, not 7x.
    """
    n = len(X)
    centroids = np.empty((k, X.shape[1]), dtype=np.float32)
    x_sq = squared_norms(X)
    pick = int(rng.integers(n))
    centroids[0] = X[pick]
    d2 = squared_euclidean(X[pick], X, x_sq_norms=x_sq)  # (N,) distance^2 to nearest seed
    d2[pick] = 0  # exactly 0, not float32 rounding noise
    for i in range(1, k):
        cumulative = np.cumsum(d2, dtype=np.float64)
        total = cumulative[-1]
        if total > 0:
            # "Roulette wheel": a uniform number in [0, total) lands in point j's slice of
            # width d2[j], so point j is drawn with probability d2[j] / total.
            candidates = np.searchsorted(cumulative, rng.random(n_trials) * total, side="right")
            candidates = np.minimum(candidates, n - 1)  # rounding at the end of the wheel
        else:
            candidates = rng.integers(n, size=n_trials)  # every point sits on a seed already
        # D^2 of every point if each candidate were added: (n_trials, N)
        new_d2 = np.minimum(d2, squared_euclidean(X[candidates], X, x_sq_norms=x_sq))
        best = int(new_d2.sum(axis=1, dtype=np.float64).argmin())
        pick = int(candidates[best])
        centroids[i] = X[pick]
        d2 = new_d2[best]
        d2[pick] = 0
    return centroids


def update_centroids(
    X: np.ndarray, labels: np.ndarray, sq_dists: np.ndarray, k: int
) -> np.ndarray:
    """New centroid = mean of its points; an empty cluster is moved onto a far-away point.

    Sums: sort the points by cluster, then sum each cluster's contiguous block in float64.
    Measured at 100K x 128, k = 256: 34 ms, against 804 ms for np.add.at, and exact.
    (`sums[labels] += X` is wrong: with repeated labels only the last write survives.)

    Empty cluster (no point chose it): the mean of nothing is 0/0. It moves onto the point
    farthest from its own centroid (largest sq_dists), so that point's cost drops to 0 and
    no other point gets worse: inertia still cannot increase.
    """
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(labels, kind="stable")
    X_sorted = X[order]
    ends = np.cumsum(counts)
    centroids = np.empty((k, X.shape[1]), dtype=np.float32)
    for c in np.flatnonzero(counts):
        block = X_sorted[ends[c] - counts[c] : ends[c]]
        centroids[c] = block.sum(axis=0, dtype=np.float64) / counts[c]
    empty = np.flatnonzero(counts == 0)
    if len(empty):
        farthest = np.argsort(sq_dists, kind="stable")[::-1][: len(empty)]
        centroids[empty] = X[farthest]
    return centroids


def kmeans(
    X: ArrayLike,
    k: int,
    *,
    init: str = "greedy-k-means++",
    max_iter: int = 25,
    tol: float = 1e-4,
    sample_size: int | None = None,
    seed: int = 0,
    n_threads: int = 1,
) -> KMeansResult:
    """Cluster the rows of X into k groups.

    init: "greedy-k-means++" (default), "k-means++" (plain D^2 seeding) or "random".

    Stops when no point changes cluster, when inertia improves by less than `tol` (relative),
    or after `max_iter` iterations (25, as in FAISS). With `sample_size`, Lloyd runs on that
    many randomly chosen rows (a centroid is a mean, and a mean of a few hundred points is
    already accurate), then every row of X is assigned once at the end; `labels` and
    `inertia` always cover all of X.

    `n_threads` threads share every assignment, not the seeding and not the update. The result is
    the same, bit for bit, for every number of threads.
    """
    X = _as_data(X)
    n = len(X)
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or not 1 <= k <= n:
        raise ValueError(f"k must be an integer between 1 and N = {n}, got {k!r}")
    if init not in INITS:
        raise ValueError(f"unknown init {init!r}, expected one of {INITS}")
    if max_iter < 1 or tol < 0:
        raise ValueError(f"need max_iter >= 1 and tol >= 0, got {max_iter}, {tol}")
    if sample_size is not None and not k <= sample_size:
        raise ValueError(f"sample_size must be at least k = {k}, got {sample_size}")

    check_threads(n_threads)
    rng = np.random.default_rng(seed)
    sampled = sample_size is not None and sample_size < n
    train = X[np.sort(rng.choice(n, size=sample_size, replace=False))] if sampled else X

    if init == "random":
        centroids = random_init(train, k, rng)
    else:
        trials = greedy_trials(k) if init == "greedy-k-means++" else 1
        centroids = kmeans_plusplus(train, k, rng, n_trials=trials)
    labels, sq_dists = assign(train, centroids, n_threads)
    history = [float(sq_dists.sum(dtype=np.float64))]
    converged = False
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        centroids = update_centroids(train, labels, sq_dists, k)
        new_labels, sq_dists = assign(train, centroids, n_threads)
        history.append(float(sq_dists.sum(dtype=np.float64)))
        changed = bool((new_labels != labels).any())
        labels = new_labels
        if not changed or history[-2] - history[-1] <= tol * history[-2]:
            converged = True
            break

    if sampled:
        labels, sq_dists = assign(X, centroids, n_threads)  # one pass over all N points
    return KMeansResult(
        centroids=centroids,
        labels=labels,
        inertia=float(sq_dists.sum(dtype=np.float64)),
        n_iter=n_iter,
        converged=converged,
        inertia_history=history,
    )
