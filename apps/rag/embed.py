"""Turn texts into vectors with MiniLM, a small pretrained network (Apache licence).

A text becomes one vector in three steps:
  1. The network gives one vector of 384 numbers for every token, each made with a view to all the
     other tokens of the text (attention).
  2. We average them (mean pooling). That is how this model was trained to be used.
  3. We scale the average to length 1, so that only its direction counts.

The network runs in PyTorch. Steps 2 and 3 are ours, in NumPy. The package sentence-transformers
does all three, but it installs scikit-learn and SciPy, and we want no other search or clustering
code near this project, not even unused.

Cost per text: the attention compares every token with every other one, so 6 layers x T^2 for T
tokens, plus a part that grows with T.
"""

from collections.abc import Callable, Sequence
from typing import Self

import numpy as np

from apps.rag.chunking import LIMIT, MODEL, REVISION

DIM = 384

Encode = Callable[[list[str]], list[list[int]]]  # texts -> their token numbers
Run = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (B, T) numbers and mask -> (B, T, D)


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One vector of length 1 per text: the average over its real tokens.

    hidden (B, T, D) are the vectors of the tokens, mask (B, T) is 1 for a token and 0 for padding.
    Padding fills shorter texts up to the length of the longest one of the batch. The network
    computes a vector there too, and it means nothing. If it were counted, a text would get another
    vector depending on what it shares a batch with.
    """
    if hidden.shape[:2] != mask.shape:
        raise ValueError(f"the mask {mask.shape} does not fit the vectors {hidden.shape}")
    tokens = mask.sum(axis=1, keepdims=True, dtype=np.float32)
    if (tokens == 0).any():
        raise ValueError("a text without any token has no vector")
    mean = np.einsum("btd,bt->bd", hidden, mask.astype(np.float32)) / tokens
    return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


class Embedder:
    """Texts in, vectors out. `Embedder.minilm()` loads the real model; tests use a tiny one."""

    def __init__(self, encode: Encode, run: Run) -> None:
        self._encode, self._run = encode, run

    @classmethod
    def minilm(cls, threads: int = 4) -> Self:
        """MiniLM, downloaded once (91 MB). `threads`: how many cores one batch may use."""
        # Imported here, so that everything else works without these large packages.
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel

        tokenizer = Tokenizer.from_pretrained(MODEL, revision=REVISION)
        tokenizer.no_truncation()  # see chunking.token_counter
        tokenizer.no_padding()
        model = AutoModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval()
        torch.set_num_threads(threads)

        def encode(texts: list[str]) -> list[list[int]]:
            return [encoding.ids for encoding in tokenizer.encode_batch(texts)]

        def run(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
            with torch.inference_mode():  # no bookkeeping for training
                out = model(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask))
            return out.last_hidden_state.numpy()

        return cls(encode, run)

    def embed(
        self,
        texts: Sequence[str],
        batch_size: int = 8,
        progress: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        """(N, D) float32 vectors of length 1, in the order of the texts.

        Texts of similar length go through the network together. A batch is as wide as its longest
        text, so a short one next to a long one would be mostly padding, and that costs as much as
        real tokens. The longest come first: if memory is too small, it shows at once. On a graphics
        card large batches are much faster. On a processor they are not (EXPERIMENTS.md, E18).

        A text of more than 256 tokens is an error. The model could only read its beginning.
        """
        if isinstance(texts, str):
            raise TypeError("texts must be a list of texts, not one text")
        tokens = self._encode(list(texts)) if len(texts) else []
        if (longest := max(map(len, tokens), default=0)) > LIMIT:
            raise ValueError(f"a text has {longest} tokens, but the model reads at most {LIMIT}")
        order = sorted(range(len(tokens)), key=lambda i: -len(tokens[i]))
        vectors = np.empty((len(tokens), DIM), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            ids = np.zeros((len(rows), len(tokens[rows[0]])), dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(rows):
                ids[row, : len(tokens[i])] = tokens[i]
                mask[row, : len(tokens[i])] = 1
            vectors[rows] = mean_pool(self._run(ids, mask), mask)
            if progress is not None:
                progress(start + len(rows))
        return vectors
