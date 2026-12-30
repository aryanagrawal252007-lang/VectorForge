"""Cutting papers into chunks. A token is a word here, so that nothing has to be downloaded."""

import random
from itertools import pairwise

import pytest

from apps.rag import chunking
from apps.rag.chunking import _cut, _fill, chunk_paper, pack, split_sentences
from apps.rag.corpus import Paper


def words(text):
    return len(text.split())


def paper(abstract, title="A Title of Five Words"):
    return Paper("2306.00001v1", title, abstract, "Ada One", "cs.LG", "2023-06-01")


def sentences(sizes):
    """A text whose sentences have these numbers of words; every word is another one."""
    return " ".join(
        " ".join(f"W{i}x{j}" for j in range(size)) + "." for i, size in enumerate(sizes)
    )


# --- sentences -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two! Three? Four", ["One.", "Two!", "Three?", "Four"]),
        ("It has 3.5 million rows. 7 models use it.", ["It has 3.5 million rows.", "7 models use it."]),
        ('He said "Stop." Then (it ended.) We left.', ['He said "Stop."', "Then (it ended.)", "We left."]),
        ("Models (e.g. BERT) work, i.e. They help.", ["Models (e.g. BERT) work, i.e. They help."]),
        ("Devlin et al. (2018) and J. Smith agree.", ["Devlin et al. (2018) and J. Smith agree."]),
        ("See Fig. 3 for A vs. B now.", ["See Fig. 3 for A vs. B now."]),
        ("Dogs, cats, etc. are found. It works.", ["Dogs, cats, etc. are found.", "It works."]),
        ("We test dogs, cats, etc. It works.", ["We test dogs, cats, etc.", "It works."]),
        ("Wait... What?! Yes.", ["Wait...", "What?!", "Yes."]),
        ("No end", ["No end"]),
        ("", []),
        ("  ", []),
        (". A", [".", "A"]),
    ],
)  # fmt: skip
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected
    assert " ".join(split_sentences(text)) == text.strip()


# --- which sentences go together -------------------------------------------------------------


def test_check_the_example_from_the_design_notes():
    assert _fill([35] * 7, 240, 50) == [range(6), range(5, 7)]  # 210 and 70 tokens
    assert pack([35] * 7, 240, 50) == [range(4), range(3, 7)]  # 140 and 140


def test_everything_in_one_chunk_if_it_fits():
    assert pack([10, 20, 30], 60, 50) == [range(3)]
    assert len(pack([10, 20, 31], 60, 50)) == 2
    assert pack([5], 5, 50) == [range(1)]
    assert pack([], 60, 50) == []


def test_without_overlap_every_sentence_comes_once():
    assert pack([30, 30, 30, 30], 60, 0) == [range(2), range(2, 4)]


def cases(n=400):
    rng = random.Random(0)
    for _ in range(n):
        limit = rng.randint(20, 250)
        sizes = [rng.randint(1, max(1, limit // rng.randint(1, 6))) for _ in range(rng.randint(1, 30))]
        yield sizes, limit, rng.choice([0, 5, 20, 50, 1000])


def test_check_no_sentence_is_lost_and_no_chunk_is_too_large():
    several = 0
    for sizes, limit, overlap in cases():
        chunks = pack(sizes, limit, overlap)
        several += len(chunks) > 1
        assert (chunks[0].start, chunks[-1].stop) == (0, len(sizes))
        for chunk in chunks:
            assert 0 < sum(sizes[i] for i in chunk) <= limit
        for a, b in pairwise(chunks):
            assert a.start < b.start <= a.stop < b.stop  # no gap, and something new in each
    assert several > 200


def test_check_the_overlap_is_as_long_as_allowed_and_no_longer():
    seen = 0
    for sizes, limit, overlap in cases():
        for a, b in pairwise(_fill(sizes, limit, overlap)):
            shared = sum(sizes[b.start : a.stop])
            room = min(overlap, limit - sizes[a.stop])  # the next sentence has to fit as well
            assert shared <= room < shared + sizes[b.start - 1]
            seen += shared > 0
    assert seen > 200


def test_check_balancing_makes_no_more_chunks_and_no_larger_ones():
    better = 0
    for sizes, limit, overlap in cases():
        plain, even = _fill(sizes, limit, overlap), pack(sizes, limit, overlap)
        assert len(even) <= len(plain)
        largest = [max(sum(sizes[i] for i in c) for c in chunks) for chunks in (plain, even)]
        assert largest[1] <= largest[0]
        better += largest[1] < largest[0]
    assert better > 50  # it does make a difference in many of them


def test_balancing_finds_the_smallest_limit():
    """The slow way: try every limit. The two agree unless a smaller limit gives fewer chunks."""
    same = tried = 0
    for sizes, limit, overlap in cases():
        fewest = len(_fill(sizes, limit, overlap))
        lowest = min(limit, max(sizes) + overlap)
        first = next(x for x in range(lowest, limit + 1) if len(_fill(sizes, x, overlap)) <= fewest)
        same += pack(sizes, limit, overlap) == _fill(sizes, first, overlap)
        tried += 1
    assert same >= 0.98 * tried


def test_balancing_does_not_cost_the_overlap():
    """At limit 100 there are two chunks as well, but the overlap of 40 would not fit any more."""
    sizes = [60, 40, 90, 10]
    assert _fill(sizes, 100, 40) == [range(2), range(2, 4)]
    assert pack(sizes, 140, 40) == [range(2), range(1, 4)]


@pytest.mark.parametrize(
    ("sizes", "limit", "overlap", "message"),
    [([10, 61], 60, 5, "61 tokens does not fit"), ([1], 0, 5, "no sense"), ([1], 9, -1, "no sense")],
)
def test_pack_refuses(sizes, limit, overlap, message):
    with pytest.raises(ValueError, match=message):
        pack(sizes, limit, overlap)


# --- papers --------------------------------------------------------------------------------------


@pytest.mark.parametrize("sizes", [[30], [20] * 12, [100, 5, 5, 90, 60], [3] * 200, [400], [1, 700, 2]])
def test_check_chunks_of_a_paper(sizes):
    p = paper(sentences(sizes))
    chunks = chunk_paper(p, words, limit=120, overlap=25)
    assert [c.number for c in chunks] == list(range(len(chunks)))
    assert {c.of for c in chunks} == {len(chunks)}
    for c in chunks:
        assert c.paper is p
        assert c.embedded == f"{p.title}\n{c.text}"
        assert c.tokens == words(c.embedded) + 2 <= 120
    found = [w for c in chunks for w in c.text.split()]
    assert list(dict.fromkeys(found)) == p.abstract.split()  # everything, in order


def test_a_short_paper_is_one_chunk_with_its_whole_text():
    [chunk] = chunk_paper(paper("It is short. It works."), words)
    assert (chunk.text, chunk.number, chunk.of) == ("It is short. It works.", 0, 1)
    assert chunk.tokens == 5 + 5 + 2


def test_a_chunk_can_be_exactly_full():
    p = paper(sentences([50, 43]))  # with title and special tokens: 100
    assert len(chunk_paper(p, words, limit=100, overlap=10)) == 1
    assert len(chunk_paper(p, words, limit=99, overlap=10)) == 2


def test_a_title_that_leaves_no_room():
    p = paper("Some text.", title="word " * 60)
    with pytest.raises(ValueError, match="paper 2306.00001v1: the title leaves only 38 of 100"):
        chunk_paper(p, words, limit=100, overlap=50)


@pytest.mark.parametrize("text", ["a" * 1000, "a" * 500 + " b", "x " + "a" * 500, "ab " * 300, "é" * 9])
def test_cut_even_without_spaces(text):
    pieces = _cut(text.strip(), len, 40)  # here every character is a token
    assert all(0 < len(piece) <= 40 for piece in pieces)
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")
    if " " in text and "aa" not in text:
        assert all(set(piece.split()) == {"ab"} for piece in pieces)  # no word was cut


def test_cut_uses_a_space_if_there_is_one():
    assert _cut("x " + "a" * 40, len, 40) == ["x", "a" * 40]
    assert _cut("a" * 40 + " x", len, 40) == ["a" * 40, "x"]
    text = "one three seventeen of " * 20
    assert " ".join(_cut(text.strip(), len, 40)) == text.strip()


def test_cut_gives_up_on_a_single_character():
    assert _cut("ab", lambda text: 50, 40) == ["a", "b"]


# --- the tokenizer and the command ---------------------------------------------------------------


def test_check_the_counter_neither_cuts_nor_fills(monkeypatch):
    """MiniLM's file asks for exactly 128 tokens. This small tokenizer has the same settings."""
    tokenizers = pytest.importorskip("tokenizers")
    names = {"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3}
    small = tokenizers.Tokenizer(tokenizers.models.WordLevel(names, "[UNK]"))
    small.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    small.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    small.enable_truncation(128)
    small.enable_padding(length=128, pad_id=1, pad_token="[PAD]")
    assert len(small.encode("one two").ids) == 128
    asked = []

    class Tokenizer:
        @staticmethod
        def from_pretrained(name, revision):
            asked.append((name, revision))
            return small

    monkeypatch.setattr(tokenizers, "Tokenizer", Tokenizer)
    count = chunking.token_counter()
    assert [count(""), count("one two"), count("word " * 300)] == [0, 2, 300]
    assert asked == [(chunking.MODEL, chunking.REVISION)]


def test_the_command(monkeypatch, capsys):
    papers = [paper(sentences([20] * 12)), paper(sentences([20] * 2)), paper(sentences([20] * 12))]
    monkeypatch.setattr(chunking, "load", lambda: papers)
    monkeypatch.setattr(chunking, "token_counter", lambda: words)
    monkeypatch.setattr("sys.argv", ["chunking", "--limit", "150", "--overlap", "20", "--show", "1"])
    chunking.main()
    out = capsys.readouterr().out
    assert "3 papers, 5 chunks of at most 150 tokens" in out
    assert "1 papers have 1\n  2 papers have 2\n" in out
    assert out.count("chunk 1 of 2") == out.count("chunk 2 of 2") == 1

    monkeypatch.setattr("sys.argv", ["chunking", "--limit", "20"])
    with pytest.raises(SystemExit, match="Error: paper 2306.00001v1: the title leaves only 13"):
        chunking.main()
