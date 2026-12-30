"""The texts that the RAG app searches: titles and abstracts of machine learning papers on arXiv.

    python -m apps.rag.corpus            download the papers of arxiv_ids.txt (about 4 min)
    python -m apps.rag.corpus --pick     choose new ones instead (about 17 min)

Which papers. arXiv has five times as many papers in our categories for June 2023 as for June
2017, so a plain random sample would hold few old ones, and a filter on an old year would find
little. We take the same number from every quarter instead (stratified sampling). Within a quarter
they do not come from one block either, which would be the work of a few days at most: the quarter
is cut into equal parts, and each part gives a few papers from a random moment on. Some well-known
papers are added by hand (KNOWN), so that there are questions whose answer everybody can check.

The same corpus for everybody. A choice is written to arxiv_ids.txt, with the version of every
paper, and that file is in git. The texts are not: they take some 8 MB and are quickly downloaded.

Being a good guest. arXiv allows one request every three seconds and one connection at a time
(https://info.arxiv.org/help/api/tou.html). Its descriptions of papers are free to use (CC0).

A download of N papers costs O(N) memory and N / 100 requests with a list, N / 20 when choosing.
"""

import argparse
import itertools
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

IDS_FILE = Path(__file__).with_name("arxiv_ids.txt")
CORPUS_FILE = Path("data/arxiv.jsonl")

URL = "https://export.arxiv.org/api/query?"
CATEGORIES = ("cs.LG", "cs.CL", "cs.CV", "cs.AI", "cs.IR", "stat.ML")
QUARTERS = [(year, quarter) for year in range(2016, 2027) for quarter in (1, 2, 3, 4)][:-1]
PAUSE = 3.0  # seconds between the end of one request and the start of the next
TRIES = 6  # the pause doubles after every failure: 3, 6, 12, 24, 48 seconds
IDS_PER_REQUEST = 100
SPARE = 5  # asked for on top, because a few papers of an answer may be withdrawn
MIN_WORDS = 30

# Chosen by hand, not sampled. The titles catch a mistyped number.
KNOWN = {
    "1301.3781": "Efficient Estimation of Word Representations in Vector Space",
    "1312.5602": "Playing Atari with Deep Reinforcement Learning",
    "1312.6114": "Auto-Encoding Variational Bayes",
    "1406.2661": "Generative Adversarial Networks",
    "1409.0473": "Neural Machine Translation by Jointly Learning to Align and Translate",
    "1412.6980": "Adam: A Method for Stochastic Optimization",
    "1502.03167": "Batch Normalization",
    "1503.02531": "Distilling the Knowledge in a Neural Network",
    "1505.04597": "U-Net",
    "1512.03385": "Deep Residual Learning for Image Recognition",
    "1603.09320": "Efficient and robust approximate nearest neighbor search using Hierarchical",
    "1607.06450": "Layer Normalization",
    "1609.02907": "Semi-Supervised Classification with Graph Convolutional Networks",
    "1702.08734": "Billion-scale similarity search with GPUs",
    "1706.03762": "Attention Is All You Need",
    "1707.06347": "Proximal Policy Optimization Algorithms",
    "1810.04805": "BERT",
    "1907.11692": "RoBERTa",
    "1908.10084": "Sentence-BERT",
    "1908.10396": "Accelerating Large-Scale Inference with Anisotropic Vector Quantization",
    "1910.10683": "Exploring the Limits of Transfer Learning with a Unified Text-to-Text",
    "2001.08361": "Scaling Laws for Neural Language Models",
    "2002.10957": "MiniLM",
    "2004.04906": "Dense Passage Retrieval for Open-Domain Question Answering",
    "2004.12832": "ColBERT",
    "2005.11401": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    "2005.14165": "Language Models are Few-Shot Learners",
    "2006.11239": "Denoising Diffusion Probabilistic Models",
    "2010.11929": "An Image is Worth 16x16 Words",
    "2103.00020": "Learning Transferable Visual Models From Natural Language Supervision",
    "2106.09685": "LoRA",
    "2201.11903": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
    "2203.02155": "Training language models to follow instructions with human feedback",
    "2205.14135": "FlashAttention",
    "2302.13971": "LLaMA",
    "2305.18290": "Direct Preference Optimization",
    "2307.03172": "Lost in the Middle",
    "2312.10997": "Retrieval-Augmented Generation for Large Language Models: A Survey",
    "2401.08281": "The Faiss library",
    "2412.15605": "Don't Do RAG",
}


@dataclass(frozen=True)
class Paper:
    """What we keep of a paper. Every field is a text without line breaks."""

    id: str  # with its version, like "1706.03762v7"
    title: str
    abstract: str
    authors: str  # "Ashish Vaswani, Noam Shazeer, ..."
    category: str  # the main one, like "cs.CL"; it need not be in CATEGORIES
    published: str  # the day of the first version, like "2017-06-12"
    comment: str = ""  # of the authors; the place where they say that a paper is withdrawn

    @property
    def number(self) -> str:
        """The id without the version."""
        return re.sub(r"v\d+$", "", self.id)

    @property
    def year(self) -> int:
        return int(self.published[:4])

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.id}"


# --- one request -----------------------------------------------------------------------------

_ready = 0.0  # the moment from which arXiv may be asked again


def ask(**params: str | int) -> list[Paper]:
    """The papers of one request (parameters: https://info.arxiv.org/help/api/user-manual.html).

    Waits until PAUSE seconds have passed since the last request. Tries again if the server is
    busy or the connection breaks, and waits twice as long each time. A request that is wrong in
    itself (HTTP 400) is not repeated.
    """
    global _ready
    request = Request(URL + urlencode(params), headers={"User-Agent": "python-client"})
    for attempt in range(TRIES):
        time.sleep(max(0.0, _ready - time.monotonic()))
        pause = PAUSE * 2**attempt
        try:
            with urlopen(request, timeout=60) as answer:
                papers = parse(answer.read())
            pause = PAUSE
            return papers
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                raise
            wanted = error.headers.get("Retry-After", "") if error.headers else ""
            pause = max(pause, float(wanted)) if wanted.isdigit() else pause
            problem: Exception = error
        except (OSError, HTTPException, ET.ParseError) as error:  # also an answer cut off halfway
            problem = error
        finally:
            _ready = time.monotonic() + pause
    raise ConnectionError(f"arXiv did not answer {TRIES} times, the last time: {problem}")


def parse(xml: bytes) -> list[Paper]:
    """The papers of an answer. arXiv writes them as Atom, an XML format for lists of entries."""
    atom, arxiv = "{http://www.w3.org/2005/Atom}", "{http://arxiv.org/schemas/atom}"

    def text(element: ET.Element, name: str) -> str:
        return " ".join((element.findtext(name) or "").split())  # titles have line breaks

    feed = ET.fromstring(xml)
    entries = feed.findall(atom + "entry")
    total = feed.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults") or "0"
    if not entries and int(total) > 0:
        raise OSError(f"arXiv found {total} papers but sent none")  # it happens; ask again
    papers = []
    for entry in entries:
        if "/api/errors" in text(entry, atom + "id"):  # an error looks like a paper named "Error"
            raise ValueError(f"arXiv refused the request: {text(entry, atom + 'summary')}")
        category = entry.find(arxiv + "primary_category")
        papers.append(
            Paper(
                id=text(entry, atom + "id").partition("/abs/")[2],
                title=text(entry, atom + "title"),
                abstract=text(entry, atom + "summary"),
                authors=", ".join(text(a, atom + "name") for a in entry.findall(atom + "author")),
                category="" if category is None else category.get("term", ""),
                published=text(entry, atom + "published")[:10],
                comment=text(entry, arxiv + "comment"),
            )
        )
    return papers


def _missing(paper: Paper) -> str | None:
    """The first field that the app relies on and that is not there, or None."""
    for name in ("id", "title", "abstract", "authors", "category"):
        if not isinstance(value := getattr(paper, name), str) or not value:
            return name
    return None if re.fullmatch(r"\d{4}-\d\d-\d\d", str(paper.published)) else "published"


# --- many requests ---------------------------------------------------------------------------


def download(requests: Sequence[dict[str, Any]], progress: Path) -> list[list[Paper]]:
    """The answer to every request, in their order.

    Each answer is added to the progress file at once, as one line with its request. After an
    interruption the same call goes on where it stopped. Requests that are not in the file, for
    example because the seed is another one, are simply asked.
    """
    progress.parent.mkdir(parents=True, exist_ok=True)
    done = _read_progress(progress)
    keys = [json.dumps(request, sort_keys=True) for request in requests]
    if old := sum(key in done for key in keys):
        print(f"{old} of {len(keys)} requests were already answered")
    with progress.open("a", encoding="utf-8") as file:
        for number, (key, request) in enumerate(zip(keys, requests, strict=True), 1):
            if key in done:
                continue
            done[key] = ask(**request)
            file.write(json.dumps([key, [asdict(paper) for paper in done[key]]]) + "\n")
            file.flush()
            os.fsync(file.fileno())  # on the disk, not only on its way there
            if number % 10 == 0 or number == len(keys):
                print(f"request {number} of {len(keys)}", flush=True)
    return [done[key] for key in keys]


def _read_progress(progress: Path) -> dict[str, list[Paper]]:
    """What the file holds. A last line that was not finished is cut off."""
    if not progress.exists():
        return {}
    data = progress.read_bytes()
    whole = data[: data.rfind(b"\n") + 1]
    if len(whole) < len(data):
        os.truncate(progress, len(whole))
    try:
        lines = [json.loads(line) for line in whole.splitlines()]
        return {key: [Paper(**paper) for paper in papers] for key, papers in lines}
    except (ValueError, TypeError) as error:
        raise ValueError(f"{progress} is damaged, delete it to begin again: {error}") from error


def clean(papers: Iterable[Paper], seen: set[str]) -> Iterator[Paper]:
    """The papers worth keeping, one by one: complete, not withdrawn, not too short, and new.

    `seen` holds the numbers and titles of those kept so far, and grows. Two entries with the same
    title are mostly one paper that was submitted twice.
    """
    withdrawn = re.compile(
        r"^\W*withdrawn"
        r"|\b(paper|article|submission|manuscript|preprint|work)\b[^.]{0,30}\bwithdrawn\b"
        r"|\bwithdrawn (by|due to|because)\b",
        re.IGNORECASE,
    )
    for paper in papers:
        names = {paper.number, paper.title.casefold()}
        if _missing(paper) or names & seen or len(paper.abstract.split()) < MIN_WORDS:
            continue
        if withdrawn.search(paper.abstract) or withdrawn.search(paper.comment):
            continue
        seen |= names
        yield paper


# --- the two ways to a corpus ------------------------------------------------------------------


def windows(parts: int, seed: int) -> list[tuple[str, str]]:
    """`parts` stretches of time per quarter, as arXiv writes them: from a random moment in each
    part to the end of that part. So two of them never overlap, and no paper comes twice."""
    rng = random.Random(seed)
    found = []
    for year, quarter in QUARTERS:
        start = datetime(year, 3 * quarter - 2, 1)
        end = datetime(year + quarter // 4, 3 * quarter % 12 + 1, 1)
        length = (end - start) / parts
        for part in range(parts):
            # Not in the last three days, or a weekend could leave too few papers.
            moment = start + part * length + rng.random() * (length - timedelta(days=3))
            last = start + (part + 1) * length - timedelta(minutes=1)
            found.append((f"{moment:%Y%m%d%H%M}", f"{last:%Y%m%d%H%M}"))
    return found


def pick(per_quarter: int, parts: int, seed: int, progress: Path) -> list[Paper]:
    """A new choice: the well-known papers, then per_quarter others from each quarter, by date."""
    if not 1 <= parts <= 20 or per_quarter < parts or per_quarter % parts:  # 20: 4.5 days each
        raise ValueError(f"{per_quarter} papers cannot be split into {parts} equal parts (1 to 20)")
    known = {"id_list": ",".join(KNOWN), "max_results": len(KNOWN)}
    _check_known(download([known], progress)[0])
    each = per_quarter // parts
    topics = " OR ".join(f"cat:{category}" for category in CATEGORIES)
    requests = [known] + [
        {
            "search_query": f"({topics}) AND submittedDate:[{first} TO {last}]",
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
            "max_results": each + SPARE,
        }
        for first, last in windows(parts, seed)
    ]
    papers, seen = [], set()
    for number, answer in enumerate(download(requests, progress)):
        papers += itertools.islice(clean(answer, seen), each if number else None)
    return papers


def _check_known(papers: Sequence[Paper]) -> None:
    titles = {paper.number: paper.title.casefold() for paper in papers}
    for number, title in KNOWN.items():
        if not titles.get(number, "").startswith(title.casefold()):
            raise ValueError(f"{number} should be {title!r}, but is {titles.get(number)!r}")


def fetch(ids: Sequence[str], progress: Path) -> list[Paper]:
    """The papers with these ids, in this order. Those that arXiv no longer has are left out."""
    requests = [
        {"id_list": ",".join(batch), "max_results": len(batch)}
        for batch in (ids[i : i + IDS_PER_REQUEST] for i in range(0, len(ids), IDS_PER_REQUEST))
    ]
    found = {paper.id: paper for answer in download(requests, progress) for paper in answer}
    if missing := [i for i in ids if i not in found]:
        print(f"arXiv did not send {len(missing)} papers: {', '.join(missing[:5])} ...")
    return [found[i] for i in ids if i in found]


# --- files ---------------------------------------------------------------------------------------


def save(papers: Iterable[Paper], path: Path) -> None:
    """One paper per line, as JSON. Replaces an old file only when the new one is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".tmp")
    with unfinished.open("w", encoding="utf-8") as file:
        for paper in papers:
            file.write(json.dumps(asdict(paper), ensure_ascii=False) + "\n")
    os.replace(unfinished, path)


def load(path: Path = CORPUS_FILE) -> list[Paper]:
    """The papers of a file made by `save`. ValueError with the line number if one is damaged."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, make it with: python -m apps.rag.corpus")
    names, papers = {field.name for field in fields(Paper)}, []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or set(record) != names:
                    raise ValueError(f"it must have exactly the fields {sorted(names)}")
                papers.append(Paper(**record))
                if name := _missing(papers[-1]):
                    raise ValueError(f"the field {name!r} is empty or wrong")
            except ValueError as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
    return papers


def describe(papers: Sequence[Paper], show: int = 0, seed: int = 0) -> str:
    """How many papers there are per year and main category, and `show` random ones to read."""
    columns = [*CATEGORIES, "other"]
    counts = Counter(
        (p.year, p.category if p.category in CATEGORIES else "other") for p in papers
    )
    lines = ["year  " + "".join(f"{c:>9}" for c in columns) + f"{'all':>9}"]
    for year in sorted({p.year for p in papers}):
        row = [counts[year, c] for c in columns]
        lines.append(f"{year}  " + "".join(f"{n:>9,}" for n in [*row, sum(row)]))
    row = [sum(n for (_, c), n in counts.items() if c == column) for column in columns]
    lines.append("all   " + "".join(f"{n:>9,}" for n in [*row, len(papers)]))
    for p in random.Random(seed).sample(papers, min(show, len(papers))):
        lines += ["", f"{p.title}  [{p.category}, {p.published}]", p.authors, p.url, p.abstract]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the papers that the RAG app searches.")
    parser.add_argument("--pick", action="store_true", help="choose new papers, by --seed")
    parser.add_argument("--per-quarter", type=int, default=120, help="with --pick")
    parser.add_argument("--parts", type=int, default=6, help="with --pick: requests per quarter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=0, metavar="N", help="print N random papers")
    parser.add_argument("--file", type=Path, default=CORPUS_FILE)
    args = parser.parse_args()
    progress = args.file.with_name(args.file.stem + ".progress.jsonl")
    try:
        if args.pick:
            papers = pick(args.per_quarter, args.parts, args.seed, progress)
            save(papers, args.file)
            IDS_FILE.write_text("".join(f"{paper.id}\n" for paper in papers))
        elif not args.file.exists():
            papers = fetch(IDS_FILE.read_text().split(), progress)
            save(papers, args.file)
        progress.unlink(missing_ok=True)
        papers = load(args.file)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. The same command goes on from here.") from None
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
    print(f"{len(papers):,} papers in {args.file}\n\n{describe(papers, args.show, args.seed)}")


if __name__ == "__main__":
    main()
