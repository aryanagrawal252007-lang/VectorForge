"""PQIndex: brute force over product-quantized vectors, m bytes each."""

from vectorforge.indexes.flat import FlatIndex
from vectorforge.indexes.hnsw_graph import _check_int
from vectorforge.quantize import LEVELS, PQ_TRAIN_SIZE, PQSettings
from vectorforge.store import VectorStore


class PQIndex(FlatIndex):
    """Score every query against every stored code with m table lookups (ProductQuantizer).

    It is FlatIndex on another kind of storage: the same scan, filters, deletes and files. What
    differs is that the vectors are only known roughly. On its own it finds the right
    neighbourhood but not the right order in it: at m = 16 on 100K clustered vectors 7% of the true
    top 10, while 88% are among the best 500 (E15). So it is a first step, to be
    followed by exact distances for the best few hundred.

    `build` learns the centroids, so it has to come before the first `add`. They then stay the same.
    If later vectors are very different, build again. For cosine the vectors are normalised before
    training and encoding; what the codes stand for is not exactly of length 1, and a search
    divides by its true length.

    Complexity (k = 256 centroids per piece):
        build           m x k-means on train_size vectors + O(N k D) to encode all of them
        add of B        O(B k D)
        search          O(k D) for the tables + O(N m) lookups + O(N + k log k) for top-k
        memory          the store: N x m B of codes + 12 B per vector + ~100 B per id (dict), and
                        the codebooks, k x D x 4 B. The original vectors are not kept
    """

    _type = "pq"

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        m: int = 16,
        *,
        train_size: int = PQ_TRAIN_SIZE,
        seed: int = 0,
    ) -> None:
        """m: bytes per vector; it has to divide dim. train_size: vectors that k-means sees, at least
        256, because there are 256 centroids. A build with fewer vectors than that works, with one
        centroid per vector (ProductQuantizer.train)."""
        _check_int("m", m, 1)
        _check_int("train_size", train_size, LEVELS)
        settings = PQSettings(int(m), int(train_size), seed)
        self._store = VectorStore(dim, metric, storage="pq", pq=settings)  # validates the others
        if dim % m:
            fits = [i for i in range(1, dim + 1) if dim % i == 0]
            raise ValueError(f"m must divide dim = {dim}, got {m}; possible: {fits}")

    @property
    def m(self) -> int:
        """Pieces per vector, and so bytes per vector."""
        return self._store.pq.m

    @property
    def train_size(self) -> int:
        return self._store.pq.train_size
