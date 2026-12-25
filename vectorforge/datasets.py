"""Seeded synthetic datasets for tests and benchmarks: random (no structure) and clustered.

A Dataset is what an experiment runs on: stored vectors, query vectors and the metric that
defines "nearest" (like the ann-benchmarks files "sift-128-euclidean", "glove-100-angular").
Real datasets (SIFT1M, GloVe) become Dataset objects too (step 39).

Queries are fresh samples from the same distribution, never copies of stored vectors: a copy
would find itself at distance 0 and make every index look better than it is.
"""

from dataclasses import dataclass

import numpy as np

from vectorforge.metrics import METRICS


@dataclass(frozen=True)
class Dataset:
    """Vectors (N, D) and queries (Q, D), float32 and read-only, plus the metric to use."""

    name: str
    vectors: np.ndarray
    queries: np.ndarray
    metric: str = "l2"

    def __post_init__(self) -> None:
        # frozen=True blocks normal assignment, so use object.__setattr__ to store the
        # cleaned-up arrays once; afterwards nothing (fields or array contents) can change.
        for field in ("vectors", "queries"):
            array = np.array(getattr(self, field), dtype=np.float32, order="C")  # own copy
            if array.ndim != 2:
                raise ValueError(f"{field} must be 2-D, got shape {array.shape}")
            array.flags.writeable = False  # cached ground truth must keep matching the data
            object.__setattr__(self, field, array)
        if self.vectors.shape[1] != self.queries.shape[1]:
            raise ValueError(
                f"vectors and queries differ in dimension: "
                f"{self.vectors.shape[1]} vs {self.queries.shape[1]}"
            )
        if self.metric not in METRICS:
            raise ValueError(f"unknown metric {self.metric!r}, expected one of {METRICS}")

    @property
    def n(self) -> int:
        return len(self.vectors)

    @property
    def dim(self) -> int:
        return self.vectors.shape[1]

    @property
    def n_queries(self) -> int:
        return len(self.queries)


def _check_sizes(n: int, dim: int, n_queries: int) -> None:
    if n < 1 or dim < 1 or n_queries < 0:
        raise ValueError(f"need n >= 1, dim >= 1, n_queries >= 0; got {n}, {dim}, {n_queries}")


def make_random(
    n: int, dim: int, n_queries: int = 1000, metric: str = "l2", seed: int = 0
) -> Dataset:
    """Standard Gaussian vectors and queries: no structure at all.

    The worst case for approximate indexes: in high dimensions every point is about as far
    from a query as every other (step 9: farthest/nearest ratio 1.5 at D = 128), so there is
    no region an index can safely skip. Brute-force speed does not depend on the data.
    """
    _check_sizes(n, dim, n_queries)
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n, dim), dtype=np.float32)
    queries = rng.standard_normal((n_queries, dim), dtype=np.float32)
    return Dataset(f"random-n{n}-d{dim}-s{seed}", vectors, queries, metric)


def gaussian_mixture(
    n: int, centres: np.ndarray, spread: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """n points, each = a randomly chosen centre + Gaussian noise of standard deviation `spread`.

    Returns (points (n, D) float32, labels (n,) int64: which centre each point came from).
    """
    labels = rng.integers(len(centres), size=n)
    points = rng.standard_normal((n, centres.shape[1]), dtype=np.float32)
    points *= np.float32(spread)
    points += centres[labels]
    return points, labels


def make_clustered(
    n: int,
    dim: int,
    n_clusters: int = 100,
    spread: float = 0.5,
    n_queries: int = 1000,
    metric: str = "l2",
    seed: int = 0,
) -> Dataset:
    """A Gaussian mixture: n_clusters centres ~ N(0, I), points scattered around them.

    Real embeddings are clumpy like this (texts on one topic sit close together), and that
    is what IVF and HNSW exploit. With centres ~ N(0, I), two centres are about sqrt(2D)
    apart (16 at D = 128) and a point is about spread * sqrt(D) from its own centre (5.7 for
    spread 0.5), so clusters are clearly separated; a larger spread blurs them together.
    """
    _check_sizes(n, dim, n_queries)
    if n_clusters < 1 or spread < 0:
        raise ValueError(f"need n_clusters >= 1 and spread >= 0, got {n_clusters}, {spread}")
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim), dtype=np.float32)
    vectors, _ = gaussian_mixture(n, centres, spread, rng)
    queries, _ = gaussian_mixture(n_queries, centres, spread, rng)
    name = f"clustered-n{n}-d{dim}-c{n_clusters}-sp{spread:g}-s{seed}"
    return Dataset(name, vectors, queries, metric)
