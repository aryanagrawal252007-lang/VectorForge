"""The corpus of the RAG app. Nothing here uses the network: arXiv is played by a function."""

import io
import json
from collections import Counter
from datetime import datetime
from http.client import IncompleteRead
from itertools import pairwise
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from xml.sax.saxutils import escape

import pytest

from apps.rag import corpus
from apps.rag.corpus import (
    KNOWN,
    Paper,
    clean,
    describe,
    download,
    fetch,
    load,
    parse,
    pick,
    save,
)

WORDS = "We study how a model learns from data and " * 5


def paper(number="2306.00001", **changes):
    values = {
        "id": f"{number}v1",
        "title": f"Paper {number}",
        "abstract": WORDS.strip(),
        "authors": "Ada One, Bo Two",
        "category": "cs.LG",
        "published": "2023-06-01",
    }
    return Paper(**{**values, **changes})


def feed(papers, total=None):
    """An answer of arXiv, with the parts that we read."""
    entries = "".join(
        f"""<entry><id>http://arxiv.org/abs/{p.id}</id><title>{escape(p.title)}</title>
        <summary>  {escape(p.abstract)}
        </summary><published>{p.published}T17:57:34Z</published><updated>2026-01-01T00:00:00Z</updated>
        {"".join(f"<author><name>{escape(a)}</name></author>" for a in p.authors.split(", "))}
        <category term="cs.XX"/><arxiv:primary_category term="{p.category}"/>
        {f"<arxiv:comment>{escape(p.comment)}</arxiv:comment>" if p.comment else ""}</entry>"""
        for p in papers
    )
    return f"""<?xml version='1.0' encoding='UTF-8'?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
        xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>{
        len(papers) if total is None else total}</opensearch:totalResults>{entries}</feed>""".encode()


class FakeArxiv:
    """Answers as arXiv does, and keeps a clock that only moves when somebody waits."""

    def __init__(self):
        self.now, self.asked_at, self.asked, self.troubles = 1000.0, [], [], []
        self.hidden = set()  # ids it does not know
        self.takes = 0.5  # seconds per answer

    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds

    def open(self, request, timeout):
        self.asked_at.append(self.now)
        self.now += self.takes
        query = {k: v[0] for k, v in parse_qs(urlsplit(request.full_url).query).items()}
        self.asked.append(query)
        if self.troubles and (trouble := self.troubles.pop(0)) is not None:
            if isinstance(trouble, BaseException):
                raise trouble
            return io.BytesIO(trouble)
        return io.BytesIO(feed(self.papers(query)))

    def papers(self, query):
        if "id_list" in query:
            ids = [i for i in query["id_list"].split(",") if i not in self.hidden]
            found = [
                paper(i.partition("v")[0], id=i if "v" in i else f"{i}v3",
                      title=KNOWN.get(i, f"Paper {i}"), published="2017-06-12")
                for i in ids
            ]  # fmt: skip
            return found[::-1]  # the order is not the one that was asked for
        first = query["search_query"].partition("[")[2][:12]
        day = datetime.strptime(first, "%Y%m%d%H%M").strftime("%Y-%m-%d")
        return [paper(f"{first}.{i}", published=day) for i in range(int(query["max_results"]))]


@pytest.fixture
def arxiv(monkeypatch):
    fake = FakeArxiv()
    monkeypatch.setattr(corpus, "urlopen", fake.open)
    monkeypatch.setattr(corpus.time, "sleep", fake.sleep)
    monkeypatch.setattr(corpus.time, "monotonic", lambda: fake.now)
    monkeypatch.setattr(corpus, "_ready", 0.0)
    return fake


# --- reading an answer -----------------------------------------------------------------------


def test_check_every_field_is_read():
    given = paper(
        "1706.03762", id="1706.03762v7", title="Attention Is\n  All You <Need>",
        authors="Ashish Vaswani, Łukasz Kaiser", category="cs.CL", published="2017-06-12",
        comment="15 pages,\n 5 figures",
    )  # fmt: skip
    [got] = parse(feed([given]))
    assert got.title == "Attention Is All You <Need>"
    assert got.comment == "15 pages, 5 figures"
    assert got.abstract == WORDS.strip()
    assert (got.id, got.authors, got.category) == (given.id, given.authors, "cs.CL")
    assert (got.published, got.year) == ("2017-06-12", 2017)  # not the day of the last update
    assert got.number == "1706.03762"
    assert got.url == "https://arxiv.org/abs/1706.03762v7"


def test_old_ids_keep_their_slash():
    assert paper(id="cs/0606100v4").number == "cs/0606100"
    assert parse(feed([paper(id="cs/0606100v4")]))[0].id == "cs/0606100v4"


def test_an_answer_without_papers():
    assert parse(feed([])) == []
    with pytest.raises(OSError, match="found 48 papers but sent none"):
        parse(feed([], total=48))


def test_an_error_that_looks_like_a_paper():
    answer = feed([paper(abstract="incorrect id format")]).replace(
        b"http://arxiv.org/abs/2306.00001v1", b"https://arxiv.org/api/errors#incorrect_id"
    )
    with pytest.raises(ValueError, match="refused the request: incorrect id format"):
        parse(answer)


# --- asking ------------------------------------------------------------------------------------


def test_check_three_seconds_between_requests(arxiv):
    for _ in range(4):
        corpus.ask(id_list="1", max_results=1)
    gaps = [b - a for a, b in pairwise(arxiv.asked_at)]
    assert gaps == [arxiv.takes + corpus.PAUSE] * 3  # from the end of one to the start of the next


@pytest.mark.parametrize(
    "trouble",
    [
        HTTPError("u", 503, "busy", None, None),
        HTTPError("u", 429, "too many", None, None),
        URLError("no network"),
        TimeoutError("slow"),
        ConnectionResetError("gone"),
        IncompleteRead(b"half"),
        feed([paper()])[:300],
        feed([], total=9),
    ],
    ids=["503", "429", "no network", "timeout", "reset", "incomplete", "cut off", "empty page"],
)
def test_trouble_is_tried_again_with_longer_waits(arxiv, trouble):
    arxiv.troubles, arxiv.takes = [trouble] * 3, 0
    assert len(corpus.ask(id_list="1", max_results=1)) == 1
    gaps = [b - a for a, b in pairwise(arxiv.asked_at)]
    assert gaps == [3, 6, 12]
    corpus.ask(id_list="1", max_results=1)
    assert arxiv.asked_at[-1] - arxiv.asked_at[-2] == 3  # back to normal


def test_a_wait_that_arxiv_asks_for_is_respected(arxiv):
    arxiv.troubles, arxiv.takes = [HTTPError("u", 503, "busy", {"Retry-After": "40"}, None)], 0
    corpus.ask(id_list="1", max_results=1)
    assert arxiv.asked_at[1] - arxiv.asked_at[0] == 40


def test_it_gives_up_in_the_end(arxiv):
    arxiv.troubles = [URLError("no network")] * 100
    with pytest.raises(ConnectionError, match="6 times, the last time: .*no network"):
        corpus.ask(id_list="1", max_results=1)
    assert len(arxiv.asked) == 6


def test_a_wrong_request_is_not_repeated(arxiv):
    arxiv.troubles = [HTTPError("u", 400, "Bad Request", None, None)]
    with pytest.raises(HTTPError):
        corpus.ask(id_list="hello", max_results=1)
    assert len(arxiv.asked) == 1


# --- interruptions -------------------------------------------------------------------------------


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), HTTPError("u", 400, "Bad", None, None)])
def test_check_an_interrupted_download_goes_on(arxiv, tmp_path, stop):
    ids = [f"2306.{i:05}v2" for i in range(950)]
    whole = fetch(ids, tmp_path / "other")
    arxiv.asked.clear()
    arxiv.troubles = [None] * 4 + [stop]
    with pytest.raises(type(stop)):
        fetch(ids, tmp_path / "progress")
    assert fetch(ids, tmp_path / "progress") == whole
    assert len(arxiv.asked) == 10 + 1  # ten requests, and the one that was stopped
    assert fetch(ids, tmp_path / "progress") == whole
    assert len(arxiv.asked) == 11


def test_check_every_place_where_a_line_can_be_cut_off(arxiv, tmp_path):
    requests = [{"id_list": f"{i}", "max_results": 1} for i in range(3)]
    path = tmp_path / "progress"
    whole = download(requests, path)
    data = path.read_bytes()
    second = data.index(b"\n") + 1
    arxiv.takes = 0
    for cut in range(second, len(data), 7):
        path.write_bytes(data[:cut])
        assert download(requests, path) == whole
        assert path.read_bytes() == data


def test_other_requests_do_not_get_old_answers(arxiv, tmp_path):
    [a] = download([{"id_list": "1", "max_results": 1}], tmp_path / "p")
    [b] = download([{"id_list": "2", "max_results": 1}], tmp_path / "p")
    assert (a[0].number, b[0].number) == ("1", "2")


@pytest.mark.parametrize("bad", ["nonsense\n", "[1]\n", '["key", [{"id": "1"}]]\n'])
def test_a_damaged_progress_file_is_named(arxiv, tmp_path, bad):
    (tmp_path / "p").write_text(bad)
    with pytest.raises(ValueError, match="p is damaged, delete it"):
        download([{"id_list": "1"}], tmp_path / "p")
    assert (tmp_path / "p").read_text() == bad


# --- which papers --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"abstract": "Too short to say anything."},
        {"abstract": ""},
        {"authors": ""},
        {"category": ""},
        {"published": ""},
        {"abstract": f"This paper has been withdrawn by the author. {WORDS}"},
        {"abstract": f"Withdrawn. {WORDS}"},
        {"comment": "This paper has been withdrawn for a revision"},
        {"comment": "withdrawn due to an error in Theorem 2"},
        {"id": "2306.00001v9", "title": "Another title"},
        {"id": "2306.00009v1", "title": "PAPER 2306.00001"},
    ],
)
def test_clean_leaves_out(bad):
    first, last = paper(), paper("2306.00005")
    assert list(clean([first, paper(**{"id": "2306.00002v1", "title": "T", **bad}), last], set())) == [
        first,
        last,
    ]


def test_clean_keeps_papers_that_only_use_the_word():
    kept = [
        paper("1", abstract=f"Funds that customers have withdrawn are predicted. {WORDS}"),
        paper("2", comment="Accepted at ICML 2023"),
    ]
    assert list(clean(kept, set())) == kept


@pytest.mark.parametrize("parts", [1, 4, 6])
def test_check_windows_are_spread_over_the_quarter_and_never_overlap(parts):
    found = [
        tuple(datetime.strptime(t, "%Y%m%d%H%M") for t in window)
        for window in corpus.windows(parts, seed=0)
    ]
    assert len(found) == 43 * parts
    assert found[0][0].year == 2016
    assert found[-1][1] == datetime(2026, 9, 30, 23, 59)
    assert all((last - first).total_seconds() > 2.99 * 86_400 for first, last in found)
    assert all(a[1] < b[0] for a, b in pairwise(found))
    per_quarter = Counter((first.year, (first.month - 1) // 3) for first, _ in found)
    assert set(per_quarter.values()) == {parts}


def test_windows_depend_on_the_seed_only():
    assert corpus.windows(6, 0) == corpus.windows(6, 0)
    assert corpus.windows(6, 0) != corpus.windows(6, 1)


def test_check_pick_takes_the_same_number_from_every_quarter(arxiv, tmp_path):
    papers = pick(24, 6, 0, tmp_path / "p")
    assert len(arxiv.asked) == 1 + 43 * 6
    assert [p.number for p in papers[:40]] == list(KNOWN)[::-1]
    sampled = Counter((p.year, (int(p.published[5:7]) - 1) // 3) for p in papers[40:])
    assert len(sampled) == 43 and set(sampled.values()) == {24}
    assert len({p.number for p in papers}) == len(papers)
    queries = {q["search_query"].partition(" AND ")[0] for q in arxiv.asked[1:]}
    assert queries == {
        "(cat:cs.LG OR cat:cs.CL OR cat:cs.CV OR cat:cs.AI OR cat:cs.IR OR cat:stat.ML)"
    }


def test_withdrawn_papers_are_replaced_by_the_spare_ones(arxiv, tmp_path, monkeypatch):
    good = arxiv.papers

    def some_withdrawn(query):
        papers = good(query)
        if "id_list" not in query:
            papers[:2] = [paper(p.number, comment="This paper is withdrawn") for p in papers[:2]]
        return papers

    monkeypatch.setattr(arxiv, "papers", some_withdrawn)
    papers = pick(24, 6, 0, tmp_path / "p")
    assert len(papers) == 40 + 43 * 24
    assert not any("withdrawn" in p.comment for p in papers)


def test_a_mistyped_number_is_found_before_the_long_download(arxiv, tmp_path, monkeypatch):
    monkeypatch.setitem(KNOWN, "1706.03762", "Another paper")
    monkeypatch.setattr(arxiv, "papers", lambda query: [paper("1706.03762", title="Attention")])
    monkeypatch.setattr(corpus, "KNOWN", {"1706.03762": "Another paper"})
    with pytest.raises(ValueError, match="1706.03762 should be 'Another paper', but is 'attention'"):
        pick(24, 6, 0, tmp_path / "p")
    assert len(arxiv.asked) == 1


@pytest.mark.parametrize(("per_quarter", "parts"), [(10, 4), (3, 6), (0, 1), (6, 0), (60, 30)])
def test_numbers_that_do_not_fit(arxiv, tmp_path, per_quarter, parts):
    with pytest.raises(ValueError, match="cannot be split"):
        pick(per_quarter, parts, 0, tmp_path / "p")
    assert not arxiv.asked


def test_fetch_keeps_the_order_and_names_what_is_missing(arxiv, tmp_path, capsys):
    ids = [f"2306.{i:05}v2" for i in range(150)]
    arxiv.hidden = {ids[3], ids[120]}
    papers = fetch(ids, tmp_path / "p")
    assert [p.id for p in papers] == [i for i in ids if i not in arxiv.hidden]
    assert f"did not send 2 papers: {ids[3]}, {ids[120]}" in capsys.readouterr().out


# --- files and the command ------------------------------------------------------------------------------


def test_save_and_load(tmp_path):
    papers = [paper(str(i), title=f"Über $x^{i}$ \u2028 \"quoted\"", comment="ok") for i in range(5)]
    save(papers, tmp_path / "new" / "c.jsonl")
    assert load(tmp_path / "new" / "c.jsonl") == papers
    assert [p.name for p in (tmp_path / "new").iterdir()] == ["c.jsonl"]


def test_an_error_while_saving_keeps_the_old_file(tmp_path):
    save([paper()], tmp_path / "c")

    def broken():
        yield paper("2")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        save(broken(), tmp_path / "c")
    assert load(tmp_path / "c") == [paper()]


@pytest.mark.parametrize(
    "line",
    ["{", "[]", "{}", '{"id": 1}', None, "title", "published"],
    ids=["cut off", "a list", "no fields", "one field", "extra field", "empty title", "bad date"],
)
def test_a_damaged_corpus_names_the_line(tmp_path, line):
    save([paper("1"), paper("2")], tmp_path / "c")
    good = json.loads((tmp_path / "c").read_text().splitlines()[0])
    if line is None:
        line = json.dumps({**good, "more": 1})
    elif line in good:
        line = json.dumps({**good, line: ""})
    with (tmp_path / "c").open("a") as file:
        file.write(line + "\n")
    with pytest.raises(ValueError, match="line 3"):
        load(tmp_path / "c")


def test_a_missing_corpus_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m apps.rag.corpus"):
        load(tmp_path / "none")


def test_describe_counts_and_shows():
    papers = [paper("1"), paper("2", category="math.OC"), paper("3", published="2024-01-01")]
    lines = describe(papers).splitlines()
    assert lines[0].split() == ["year", *corpus.CATEGORIES, "other", "all"]
    assert [line.split() for line in lines[1:]] == [
        ["2023", "1", "0", "0", "0", "0", "0", "1", "2"],
        ["2024", "1", "0", "0", "0", "0", "0", "0", "1"],
        ["all", "2", "0", "0", "0", "0", "0", "1", "3"],
    ]
    assert describe(papers, show=9).count("https://arxiv.org/abs/") == 3


def test_the_command(arxiv, tmp_path, monkeypatch, capsys):
    ids, file = tmp_path / "ids.txt", tmp_path / "data" / "c.jsonl"
    monkeypatch.setattr(corpus, "IDS_FILE", ids)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["corpus", "--file", str(file), *args])
        corpus.main()
        return capsys.readouterr().out

    arxiv.troubles = [None] * 7 + [KeyboardInterrupt()]
    with pytest.raises(SystemExit, match="goes on from here"):
        run("--pick", "--per-quarter", "6")
    assert not ids.exists() and not file.exists()
    assert "7 of 259 requests were already answered" in run("--pick", "--per-quarter", "6")
    papers = load(file)
    assert len(papers) == 40 + 43 * 6
    assert ids.read_text().split() == [p.id for p in papers]
    assert [p.name for p in file.parent.iterdir()] == ["c.jsonl"]  # the progress file is gone

    asked = len(arxiv.asked)
    assert "298 papers" in run()  # it is there already
    assert len(arxiv.asked) == asked
    file.unlink()
    run()
    assert [p.id for p in load(file)] == ids.read_text().split()
    assert len(arxiv.asked) == asked + 3  # 298 ids, 100 at a time
    file.write_text("{\n")
    with pytest.raises(SystemExit, match="Error: .*line 1"):
        run()
