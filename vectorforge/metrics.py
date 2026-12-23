"""Similarity and distance functions, written from scratch with NumPy.

Shapes used everywhere in this module:
    q : one query (D,) or a batch of queries (Q, D)
    X : the stored vectors (N, D)
    result : one score per stored vector, (N,) for one query or (Q, N) for a batch

All maths runs in float32: half the memory of float64, twice the numbers per SIMD
instruction, and far more precision than ranking needs.
"""

import numpy as np
from numpy.typing import ArrayLike

METRICS = ("l2", "cosine", "dot")


def _as_float32(a: ArrayLike) -> np.ndarray:
    """Return `a` as a float32 array. No copy is made if it already is one."""
    return np.asarray(a, dtype=np.float32)


def _check_pair(q: ArrayLike, X: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert a query (or batch) and the stored vectors to float32 and check their shapes.

    Failing here, with a clear message, beats a confusing NumPy broadcasting error
    (or worse, a silently wrong broadcast) deep inside a formula.
    """
    q, X = _as_float32(q), _as_float32(X)
    if X.ndim != 2:
        raise ValueError(f"X must have shape (N, D), got {X.shape}")
    if q.ndim not in (1, 2):
        raise ValueError(f"q must have shape (D,) or (Q, D), got {q.shape}")
    if q.shape[-1] != X.shape[1]:
        raise ValueError(f"dimension mismatch: q has D={q.shape[-1]}, X has D={X.shape[1]}")
    return q, X


def squared_norms(X: ArrayLike) -> np.ndarray:
    """Squared length ||x||^2 of every row: (D,) -> scalar, (N, D) -> (N,). O(ND) time.

    einsum "...d,...d->..." means: multiply each row with itself element by element and
    sum over d. Unlike (X * X).sum(axis=-1) it never builds an (N, D) temporary array.
    Public because the vector store precomputes these at insert time for L2 search, and
    must compute them exactly the way squared_euclidean does.
    """
    X = _as_float32(X)
    return np.einsum("...d,...d->...", X, X)


def l2_norms(X: ArrayLike) -> np.ndarray:
    """Length ||x|| of every row: (D,) -> scalar, (N, D) -> (N,). O(ND) time, O(N) memory."""
    return np.sqrt(squared_norms(X))


def normalize(X: ArrayLike) -> np.ndarray:
    """Scale every row to length 1, so that cosine similarity becomes a plain dot product.

    A zero vector has no direction, so it stays all zeros instead of becoming 0/0 = NaN:
    one NaN would silently break every later sort and top-K.
    Returns a new array (the caller's data is never modified). O(ND) time and memory.
    """
    X = _as_float32(X)
    norms = l2_norms(X)
    safe_norms = np.where(norms == 0, 1, norms)  # dividing a zero row by 1 keeps it zero
    return X / safe_norms[..., None]


def dot_product(q: ArrayLike, X: ArrayLike) -> np.ndarray:
    """q . x for every stored row x. Bigger = more similar.

    One matrix multiply handles both cases: (D,) @ (D, N) -> (N,) and (Q, D) @ (D, N) -> (Q, N).
    NumPy hands it to BLAS (SIMD, cache blocking, several cores). X.T is a view, not a copy.
    Time O(QND), memory O(QN) for the result.
    """
    q, X = _check_pair(q, X)
    return q @ X.T


def cosine_similarity(q: ArrayLike, X: ArrayLike) -> np.ndarray:
    """cos(angle) between q and every stored row, in [-1, 1]. Bigger = more similar.

    Computed as (q . x) / (||q|| ||x||) without normalising X first, which would copy
    all N x D values. A pair involving a zero vector scores 0 (no direction = unrelated).
    Time O(QND), memory O(QN).
    """
    q, X = _check_pair(q, X)
    dots = q @ X.T
    denom = l2_norms(q)[..., None] * l2_norms(X)  # (N,) or (Q, N), like dots
    sims = np.divide(dots, denom, out=np.zeros_like(dots), where=denom != 0)
    # Rounding can give 1.0000001; clip so that 1 - cos is never negative.
    return np.clip(sims, -1, 1, out=sims)


def squared_euclidean(
    q: ArrayLike, X: ArrayLike, x_sq_norms: ArrayLike | None = None
) -> np.ndarray:
    """||q - x||^2 for every stored row x. Smaller = more similar.

    Uses ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2: the middle term is one BLAS matrix
    multiply, and ||x||^2 can be computed once at insert time and passed in as
    `x_sq_norms` (shape (N,)). Computing q - x directly would need a (Q, N, D)
    temporary: 51 GB for 100 queries against 1M x 128.

    Precision: float32 rounding error grows with ||x||^2, so two nearly equal large
    numbers cancel badly and a tiny true distance can come out slightly negative. We
    clip at 0; near-duplicates of large-valued vectors cannot be ordered reliably.
    Time O(QND), memory O(QN).
    """
    q, X = _check_pair(q, X)
    if x_sq_norms is None:
        x_sq_norms = squared_norms(X)
    else:
        x_sq_norms = _as_float32(x_sq_norms)
        if x_sq_norms.shape != (X.shape[0],):
            raise ValueError(f"x_sq_norms must have shape ({X.shape[0]},), got {x_sq_norms.shape}")
    # In-place steps on one (Q, N) array: no extra temporaries of that size.
    dists = q @ X.T
    dists *= -2
    dists += squared_norms(q)[..., None]
    dists += x_sq_norms
    return np.maximum(dists, 0, out=dists)


def distance(q: ArrayLike, X: ArrayLike, metric: str) -> np.ndarray:
    """Score q against every stored row so that SMALLER = MORE SIMILAR, for every metric.

        "l2"     -> ||q - x||^2   (0 = identical)
        "cosine" -> 1 - cos       (0 = same direction, 1 = unrelated, 2 = opposite)
        "dot"    -> -(q . x)      (most negative = most similar)

    One convention means every index can share the same top-K code (smallest wins).
    Shapes: (D,) -> (N,), (Q, D) -> (Q, N). Time O(QND), memory O(QN).
    """
    if metric == "l2":
        return squared_euclidean(q, X)
    if metric == "cosine":
        sims = cosine_similarity(q, X)
        return np.subtract(1, sims, out=sims)
    if metric == "dot":
        dots = dot_product(q, X)
        return np.negative(dots, out=dots)
    raise ValueError(f"unknown metric {metric!r}, expected one of {METRICS}")
