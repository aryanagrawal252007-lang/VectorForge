"""Vectors made smaller by rounding: one byte per number, or one byte per piece of a vector.

    ScalarQuantizer    int8: every number is rounded to one of 256 levels       D bytes per vector
    ProductQuantizer   PQ: every piece is replaced by one of 256 typical ones   m bytes per vector

Both learn from data (`train`), turn vectors into codes (`encode`) and codes into the vectors they
stand for (`decode`). Neither decodes anything during a search.
"""

from typing import NamedTuple, Self

import numpy as np

from vectorforge.indexes.kmeans import assign, kmeans
from vectorforge.metrics import squared_norms

LEVELS = 256  # as many as one byte can count: the codes 0 to 255
PQ_TRAIN_SIZE = 40 * LEVELS  # vectors to learn from; 6 times as many gave nothing more (E15)
_ENCODE_ROWS = 8192  # rows rounded at a time, so that the temporary floats stay small


class ScalarQuantizer:
    """The levels of every dimension: `low`, then a step of `step`, then the next, 255 times.

    Example, one dimension with values from -2.0 to 3.1: the step is 5.1 / 255 = 0.02. The value
    0.537 lies 126.85 steps above -2.0, so its code is 127, and that decodes to 0.54.

    An error is at most half a step, for values inside the range. Every dimension has its own
    range, because one with small values would get only a few levels of a range made for all.

    The range is fixed by `train`. A value outside it gets the nearest end, 0 or 255. Moving the
    range later would mean decoding and rounding everything again, and the errors would add up.

    min and max are simple and lose nothing at the ends, but one extreme value makes the steps
    large for all the others (EXPERIMENTS.md, E14).

    Complexity: train, encode and decode O(ND); memory 8 B per dimension.
    """

    def __init__(self, low: np.ndarray, step: np.ndarray) -> None:
        # Copies that nobody can change: with other levels, all stored codes would mean
        # something else. Always the same kind of array, or Numba would compile again.
        self.low = np.array(low, dtype=np.float32)
        self.step = np.array(step, dtype=np.float32)
        self.low.flags.writeable = self.step.flags.writeable = False
        if not (np.isfinite(self.low).all() and np.isfinite(self.step).all()):
            raise ValueError("the levels must be finite numbers")
        if (self.step < 0).any():
            raise ValueError("a step cannot be negative")

    @classmethod
    def train(cls, X: np.ndarray) -> Self:
        """The levels from the smallest to the largest value of every dimension of X (N, D)."""
        if len(X) == 0:
            raise ValueError("need at least one vector to find the range of the values")
        low, high = X.min(axis=0), X.max(axis=0)
        # float64: high - low can be too large for float32 although both fit into it.
        return cls(low, (high.astype(np.float64) - low) / (LEVELS - 1))

    @property
    def nbytes(self) -> int:
        return self.low.nbytes + self.step.nbytes

    def encode(self, X: np.ndarray) -> np.ndarray:
        """The codes of X (N, D), uint8: how many steps each value is above `low`, rounded."""
        codes = np.empty(X.shape, dtype=np.uint8)
        # All values of a dimension were equal: its step is 0, and any code decodes to `low`.
        step = np.where(self.step == 0, 1, self.step)
        for start in range(0, len(X), _ENCODE_ROWS):
            steps = X[start : start + _ENCODE_ROWS] - self.low
            steps /= step
            np.rint(steps, out=steps)
            codes[start : start + _ENCODE_ROWS] = np.clip(steps, 0, LEVELS - 1, out=steps)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """The float32 vectors that the codes stand for: low + code x step."""
        X = codes.astype(np.float32)
        X *= self.step
        X += self.low
        return X

    def weights(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(W, offsets), so that q . x = offset + w . code for every stored x, without decoding.

        q . (low + step * code) = q . low  +  (q * step) . code: the first part is the same for
        all stored vectors, and so are the weights q * step. Queries are (Q, D), W too.
        """
        return queries * self.step, queries @ self.low


class PQSettings(NamedTuple):
    """How to train a ProductQuantizer; saved with the index, for its next build."""

    m: int = 16  # pieces per vector, and so bytes per vector
    train_size: int = PQ_TRAIN_SIZE  # vectors that k-means sees, chosen at random
    seed: int = 0


def training_rows(n: int, settings: PQSettings) -> np.ndarray:
    """Which of n vectors to learn from: train_size of them at random, or all if there are fewer."""
    if n <= settings.train_size:
        return np.arange(n)
    rng = np.random.default_rng(settings.seed)
    return np.sort(rng.choice(n, size=settings.train_size, replace=False))


class ProductQuantizer:
    """Every vector cut into m pieces, and every piece replaced by the nearest of 256 centroids.

    Example, 4 numbers in m = 2 pieces, with 3 centroids each:

        piece 1: (0, 0) (1, 0) (0, 1)        x    = (1.1, 0.2,  4.0, 2.9)
        piece 2: (4, 3) (0, 0) (1, 5)        code = (1, 0), which stands for (1, 0, 4, 3)

    Why pieces: 16 codebooks of 256 centroids can be combined in 256^16 ways, but only 16 x 256
    short centroids are stored and searched. One k-means for whole vectors could never have so many.

    Distances (ADC, asymmetric distance computation): the squared distance to a vector is the sum
    over its pieces, and a piece can only be one of 256. So `tables` computes the 256 possible
    summands of every piece once per query, and the distance to a code is m lookups, added up.
    The query is not rounded.

    The centroids of a piece are found by k-means on that piece alone. That treats the pieces as
    independent: if two pieces belong together, PQ does not notice.

    Complexity (k = 256 centroids): train m x k-means, O(rounds x train_size x k x D) in total;
    encode O(N k D); decode O(N D); tables O(k D) per query; memory k x D x 4 B, whatever m is.
    """

    def __init__(self, codebooks: np.ndarray) -> None:
        # A copy that nobody can change: with other centroids, all stored codes would mean
        # something else.
        self.codebooks = np.array(codebooks, dtype=np.float32, order="C")  # (m, k, D / m)
        self.codebooks.flags.writeable = False
        if self.codebooks.ndim != 3 or not 1 <= self.k <= LEVELS:
            raise ValueError(f"codebooks must have shape (m, k, D / m), got {codebooks.shape}")
        if not np.isfinite(self.codebooks).all():
            raise ValueError("the centroids must be finite numbers")

    @classmethod
    def train(cls, X: np.ndarray, settings: PQSettings) -> Self:
        """Find the centroids of every piece with our own k-means, on a sample of X (N, D).

        The same sample for all pieces. With fewer than 256 vectors the codebooks are smaller: k is
        the number of vectors, and every one of them is a centroid. These vectors are then stored
        exactly, but ones added later are rounded to those few, which is coarse. So build again
        once there are more.

        For cosine, X has to have unit length already, like the vectors to encode later: the
        VectorStore normalises both. Decoded vectors are not exactly of length 1. On average they
        are shorter, because a centroid is a mean and lies further inside than its vectors, but
        single ones can be longer (E15: 0.71 to 1.01 at 128 dimensions and m = 16).
        """
        if len(X) == 0:
            raise ValueError("need at least one vector to find the centroids")
        if len(X) > settings.train_size:
            X = X[training_rows(len(X), settings)]
        k, pieces = min(LEVELS, len(X)), _pieces(X, settings.m)
        return cls(np.stack([kmeans(piece, k, seed=settings.seed).centroids for piece in pieces]))

    @property
    def m(self) -> int:
        return self.codebooks.shape[0]

    @property
    def k(self) -> int:
        """Centroids per piece: 256, or fewer if there were fewer vectors to learn from."""
        return self.codebooks.shape[1]

    @property
    def nbytes(self) -> int:
        return self.codebooks.nbytes

    def encode(self, X: np.ndarray) -> np.ndarray:
        """The codes of X (N, D), (N, m) uint8: the number of the nearest centroid per piece."""
        codes = np.empty((len(X), self.m), dtype=np.uint8)
        for j, piece in enumerate(_pieces(X, self.m)):
            codes[:, j] = assign(piece, self.codebooks[j])[0]
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """The float32 vectors that the codes stand for: the centroids, one after the other."""
        pieces = self.codebooks[np.arange(self.m), codes]  # (N, m, D / m)
        return pieces.reshape(len(codes), -1)

    def tables(self, queries: np.ndarray, metric: str) -> np.ndarray:
        """(Q, m, k) float32: what every centroid contributes to the score of every query.

        "l2": the squared distance between the query's piece and the centroid. Otherwise their dot
        product. Both simply add up over the pieces of a vector.
        """
        pieces = queries.reshape(len(queries), self.m, -1)
        # One matrix multiply per piece: (m, Q, d) @ (m, d, k) -> (m, Q, k).
        dots = pieces.transpose(1, 0, 2) @ self.codebooks.transpose(0, 2, 1)
        if metric == "l2":  # ||q - c||^2 = ||q||^2 - 2 q.c + ||c||^2
            dots *= -2
            dots += squared_norms(pieces).T[:, :, None]
            dots += squared_norms(self.codebooks)[:, None, :]
            np.maximum(dots, 0, out=dots)
        return np.ascontiguousarray(dots.transpose(1, 0, 2))


def _pieces(X: np.ndarray, m: int) -> list[np.ndarray]:
    """X (N, D) cut into m matrices (N, D / m), each contiguous in memory for BLAS."""
    return [np.ascontiguousarray(piece) for piece in np.split(X, m, axis=1)]
