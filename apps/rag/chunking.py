"""Cut a paper into chunks: the pieces of text that get one vector each.

    python -m apps.rag.chunking --show 2      cut the whole corpus and print two papers

Why cut at all. MiniLM, our embedding model, reads at most 256 tokens and drops the rest without a
warning. (A token is a word, or a piece of a rarer word.) The end of a long abstract, where the
results are, could never be found. And one vector for many topics is close to none of them.

How. A chunk is made of whole sentences. The next one begins with the last sentences of the one
before (overlap), so that a thought at the border is complete in at least one of them. The title
stands in front of every chunk when it is embedded, or the second half of an abstract would not
say what "our method" is about.

Costs O(S log limit) for S sentences, plus counting the tokens once.
"""

import argparse
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from apps.rag.corpus import Paper, load

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # so that nobody gets another version later
LIMIT = 256  # tokens that MiniLM reads
SPECIAL = 2  # of them are [CLS] and [SEP], which the model puts around every text
OVERLAP = 50

# A full stop after these does not end a sentence. "etc." and "i.i.d." are not here: they often do.
ABBREVIATIONS = {
    "a.k.a.", "al.", "approx.", "cf.", "dr.", "e.g.", "eq.", "eqs.", "fig.", "figs.", "i.e.",
    "mr.", "mrs.", "prof.", "ref.", "refs.", "resp.", "sec.", "st.", "tab.", "vs.", "viz.",
}  # fmt: skip

Count = Callable[[str], int]  # how many tokens a text has


@dataclass(frozen=True)
class Chunk:
    paper: Paper
    number: int  # 0, 1, ... in its paper
    of: int  # how many chunks the paper has
    text: str  # whole sentences; what a person and the language model get to read
    tokens: int  # of `embedded`, with the special ones

    @property
    def embedded(self) -> str:
        """What the vector is made from."""
        return f"{self.paper.title}\n{self.text}"


# --- sentences -------------------------------------------------------------------------------


def split_sentences(text: str) -> list[str]:
    """The sentences of a text. Joined with spaces they give the text back.

    A sentence ends with . ! or ? before a space, unless a small letter follows ("etc. are") or
    the word is an abbreviation or an initial ("et al. (2019)", "J. Smith"). Some borders are missed
    that way. That does little harm: the chunk is filled with a larger piece.
    """
    sentences, start = [], 0
    for end in re.finditer(r"[.!?][\"')\]}”’]*\s+", text):
        word = text[start : end.start() + 1].split()[-1].lstrip("\"'([{“‘")
        if word.lower() in ABBREVIATIONS or re.fullmatch(r"[A-Z]\.", word):
            continue
        if text[end.end() : end.end() + 1].islower():
            continue
        sentences.append(text[start : end.end()].strip())
        start = end.end()
    if rest := text[start:].strip():
        sentences.append(rest)
    return sentences


def _cut(text: str, count: Count, room: int) -> list[str]:
    """Pieces of at most `room` tokens: halves of halves, cut at a space if there is one."""
    if count(text) <= room or len(text) < 2:
        return [text]
    middle = len(text) // 2
    at = text.rfind(" ", 1, middle + 1)
    if at < 0:
        at = text.find(" ", middle, -1)
    if at < 0:
        at = middle
    return _cut(text[:at].strip(), count, room) + _cut(text[at:].strip(), count, room)


# --- which sentences go together -------------------------------------------------------------


def pack(sizes: Sequence[int], limit: int, overlap: int) -> list[range]:
    """The sentences of every chunk, given their numbers of tokens.

    As few chunks as filling them one after the other needs, but of similar size. For seven
    sentences of 35 tokens, limit 240 and overlap 50, plain filling gives 0-5 and 5-6: the second
    chunk has 70 tokens, and half of them are repeated. The smallest limit that still gives two
    chunks is 140, and with it they are 0-3 and 3-6.

    That limit is found by bisection. It is never so small that the longest sentence and a full
    overlap do not fit together, or the chunks would become even at the cost of the overlap.
    """
    if overlap < 0 or limit < 1:
        raise ValueError(f"limit {limit} and overlap {overlap} make no sense")
    if max(sizes, default=0) > limit:
        raise ValueError(f"a sentence of {max(sizes)} tokens does not fit into {limit}")
    fewest = len(_fill(sizes, limit, overlap))
    low, high = min(limit, max(sizes, default=0) + overlap), limit  # high always works
    while low < high:
        middle = (low + high) // 2
        if len(_fill(sizes, middle, overlap)) <= fewest:
            high = middle
        else:
            low = middle + 1
    return _fill(sizes, high, overlap)


def _fill(sizes: Sequence[int], limit: int, overlap: int) -> list[range]:
    """Fill a chunk until the next sentence does not fit, then begin another one.

    It begins with those last sentences of the one before that have at most `overlap` tokens, and
    that leave enough room for the next sentence. So every chunk has at least one new sentence.
    """
    chunks, start, used = [], 0, 0
    for i, size in enumerate(sizes):
        if used + size > limit:
            chunks.append(range(start, i))
            start, used = i, 0
            while used + sizes[start - 1] <= min(overlap, limit - size):
                start -= 1
                used += sizes[start]
        used += size
    if sizes:
        chunks.append(range(start, len(sizes)))
    return chunks


# --- papers --------------------------------------------------------------------------------------


def chunk_paper(
    paper: Paper, count: Count, limit: int = LIMIT, overlap: int = OVERLAP
) -> list[Chunk]:
    """The chunks of a paper: at most `limit` tokens each, with the title and the special ones.

    `count` must not count special tokens, and two texts with a space between them must have as
    many tokens as both alone. That is true for MiniLM, which cuts at spaces first.
    """
    taken = count(paper.title) + SPECIAL
    if (room := limit - taken) <= overlap:
        raise ValueError(f"paper {paper.id}: the title leaves only {room} of {limit} tokens")
    sentences = [p for s in split_sentences(paper.abstract) for p in _cut(s, count, room)]
    sizes = [count(sentence) for sentence in sentences]
    packed = pack(sizes, room, overlap)
    return [
        Chunk(
            paper=paper,
            number=number,
            of=len(packed),
            text=" ".join(sentences[i] for i in members),
            tokens=taken + sum(sizes[i] for i in members),
        )
        for number, members in enumerate(packed)
    ]


def token_counter() -> Count:
    """Counts with MiniLM's own tokenizer. The first call downloads it (0.5 MB)."""
    # Imported here, so that everything else works without this package.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(MODEL, revision=REVISION)
    # Its file says: cut and fill every text to exactly 128 tokens. Then every count would be 128.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut the corpus into chunks and describe them.")
    parser.add_argument("--limit", type=int, default=LIMIT, help="tokens per chunk, all included")
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    parser.add_argument("--show", type=int, default=0, metavar="N", help="print N cut papers")
    args = parser.parse_args()
    try:
        cut = partial(chunk_paper, count=token_counter(), limit=args.limit, overlap=args.overlap)
        papers = [cut(paper) for paper in load()]
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
    chunks = [chunk for paper in papers for chunk in paper]
    tokens = sorted(chunk.tokens for chunk in chunks)
    print(f"{len(papers):,} papers, {len(chunks):,} chunks of at most {args.limit} tokens")
    for of, n in sorted(Counter(map(len, papers)).items()):
        print(f"  {n:,} papers have {of}")
    print(f"  tokens per chunk: {tokens[0]} to {tokens[-1]}, {tokens[len(tokens) // 2]} in the middle")
    for paper in [paper for paper in papers if len(paper) > 1][: args.show]:
        print(f"\n{paper[0].paper.title}  [{paper[0].paper.id}]")
        for chunk in paper:
            print(f"\n  chunk {chunk.number + 1} of {chunk.of}, {chunk.tokens} tokens: {chunk.text}")


if __name__ == "__main__":
    main()
