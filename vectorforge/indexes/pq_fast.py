"""The inner loop of a search on PQ codes, compiled to machine code with Numba (see hnsw_fast.py)."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def table_sums(tables: np.ndarray, codes: np.ndarray, sums: np.ndarray) -> None:
    """flat._table_sums: sums[q, row] = tables[q, 0, codes[row, 0]] + tables[q, 1, codes[row, 1]] + ...

    A code must be smaller than the length of a table: nothing here checks it. Codes made by
    `encode` are, and VectorStore.from_saved checks those that come from a file.

    nogil: other threads run at the same time. They write to other rows of the results.
    """
    for q in range(len(tables)):
        table = tables[q]
        for row in range(len(codes)):
            total = np.float32(0)
            for j in range(codes.shape[1]):
                total += table[j, codes[row, j]]
            sums[q, row] = total
