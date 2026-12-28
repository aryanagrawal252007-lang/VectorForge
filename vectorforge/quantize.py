"""Scalar quantization: every number of a vector rounded to one of 256 levels, 1 byte each."""

from typing import Self

import numpy as np

LEVELS = 256  # as many as one byte can count: the codes 0 to 255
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
