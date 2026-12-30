"""From chunks to vectors to a collection. A tiny model stands in for MiniLM: every word has a
fixed random vector, so texts that share words are similar. Nothing is downloaded."""

import zlib

import numpy as np
import pytest

from apps.rag import index as rag
from apps.rag.chunking import LIMIT, MODEL, REVISION, chunk_paper
from apps.rag.corpus import Paper
from apps.rag.embed import DIM, Embedder, mean_pool
from vectorforge.engine import VectorForge


def words(text):
    return len(text.split())


class TinyModel:
    """Like the real one, it gives padding a vector too, and a large one, so that a mistake with
    the mask cannot stay hidden."""

    def __init__(self):
        self.shapes = []
        self.table = np.random.default_rng(0).standard_normal((5_000, DIM)).astype(np.float32)
        self.table[0] = 100

    def encode(self, texts):
        return [[1, *(3 + zlib.crc32(w.encode()) % 4_900 for w in t.lower().split()), 2] for t in texts]

    def run(self, ids, mask):
        assert ids.dtype == mask.dtype == np.int64
        assert set(np.unique(mask)) <= {0, 1}
        self.shapes.append(ids.shape)
        return self.table[ids]


@pytest.fixture
def model():
    return TinyModel()


@pytest.fixture
def embedder(model):
    return Embedder(model.encode, model.run)


PAPERS = [
    Paper("1706.00001v1", "Attention Networks", "We use attention for translation. " * 3,
          "Ada One, Bo Two", "cs.CL", "2017-06-12"),
    Paper("2006.00002v2", "Graph Search", "A graph walk finds near vectors. " * 30,
          "Cy Three", "cs.DS", "2020-06-30"),
    Paper("2306.00003v1", "Attention Again", "New attention for long texts. " * 3,
          "Di Four", "cs.CL", "2023-06-01"),
]  # fmt: skip
CHUNKS = [chunk for paper in PAPERS for chunk in chunk_paper(paper, words, limit=80, overlap=10)]


# --- averaging ---------------------------------------------------------------------------------


def test_check_the_example_from_the_design_notes():
    hidden = np.array([[[1, 0], [0, 1], [8, 0]]], dtype=np.float32)  # "fast", "search", padding
    np.testing.assert_allclose(mean_pool(hidden, np.array([[1, 1, 0]])), [[0.7071, 0.7071]], atol=1e-4)
    np.testing.assert_allclose(mean_pool(hidden, np.array([[1, 1, 1]])), [[0.9939, 0.1104]], atol=1e-4)


def test_mean_pool_agrees_with_a_plain_loop():
    rng = np.random.default_rng(1)
    hidden = rng.standard_normal((6, 9, 5)).astype(np.float32)
    lengths = [9, 1, 4, 7, 2, 5]
    mask = np.array([[int(t < n) for t in range(9)] for n in lengths])
    got = mean_pool(hidden, mask)
    for row, n in enumerate(lengths):
        mean = hidden[row, :n].mean(axis=0)
        np.testing.assert_allclose(got[row], mean / np.linalg.norm(mean), rtol=1e-5)
    assert got.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(got, axis=1), 1, rtol=1e-6)


def test_mean_pool_refuses():
    with pytest.raises(ValueError, match="does not fit"):
        mean_pool(np.zeros((2, 3, 4)), np.ones((2, 4)))
    with pytest.raises(ValueError, match="without any token"):
        mean_pool(np.ones((2, 3, 4)), np.array([[1, 0, 0], [0, 0, 0]]))


# --- embedding -----------------------------------------------------------------------------------


TEXTS = [" ".join(f"w{i}x{j}" for j in range(n)) for i, n in enumerate([3, 40, 1, 90, 12, 3, 60, 7])]


@pytest.mark.parametrize("batch_size", [1, 2, 3, 8, 100])
def test_check_a_vector_does_not_depend_on_the_batch(embedder, batch_size):
    alone = np.vstack([embedder.embed([text]) for text in TEXTS])
    got = embedder.embed(TEXTS, batch_size=batch_size)
    np.testing.assert_allclose(got, alone, atol=1e-6)
    assert (got.shape, got.dtype) == ((8, DIM), np.float32)
    assert len(np.unique(got.round(4), axis=0)) == 8


def test_texts_of_similar_length_share_a_batch(embedder, model):
    embedder.embed(TEXTS, batch_size=2)
    assert model.shapes == [(2, 92), (2, 42), (2, 9), (2, 5)]  # with the two special tokens


def test_embed_without_texts_and_with_an_empty_one(embedder):
    assert embedder.embed([]).shape == (0, DIM)
    assert np.isfinite(embedder.embed([""])).all()  # the special tokens are there


def test_check_nothing_is_cut_off_silently(embedder, model):
    assert embedder.embed(["word " * (LIMIT - 2)]).shape == (1, DIM)
    model.shapes.clear()
    with pytest.raises(ValueError, match="257 tokens, but the model reads at most 256"):
        embedder.embed(["fine", "word " * (LIMIT - 1)])
    assert model.shapes == []


def test_one_text_instead_of_a_list(embedder):
    with pytest.raises(TypeError, match="a list of texts"):
        embedder.embed("attention")


def test_progress_is_told(embedder):
    told = []
    embedder.embed(TEXTS, batch_size=3, progress=told.append)
    assert told == [3, 6, 8]


# --- the collection --------------------------------------------------------------------------------


@pytest.fixture
def db(embedder):
    return rag.make_collection(CHUNKS, embedder.embed([c.embedded for c in CHUNKS]))


def test_check_every_vector_has_the_metadata_of_its_chunk(db):
    assert len(db) == len(CHUNKS) > len(PAPERS)
    assert db.info()["index"] == "hnsw" and db.metric == "cosine"
    for i, chunk in enumerate(CHUNKS):
        stored = db.metadata(i)
        assert stored["text"] == chunk.text
        assert (stored["arxiv_id"], stored["title"]) == (chunk.paper.id, chunk.paper.title)
        assert (stored["chunk"], stored["of"]) == (chunk.number, chunk.of)
        assert (stored["year"], stored["category"]) == (chunk.paper.year, chunk.paper.category)
        assert stored["url"] == f"https://arxiv.org/abs/{chunk.paper.id}"
        assert (stored["authors"], stored["published"]) == (chunk.paper.authors, chunk.paper.published)


def test_check_search_finds_the_topic(db, embedder):
    found = rag.search(db, embedder, "attention translation", k=2)
    assert [f.chunk["title"] for f in found] == ["Attention Networks", "Attention Again"]
    assert found[0].similarity > found[1].similarity
    assert rag.search(db, embedder, "graph walk", k=1)[0].chunk["title"] == "Graph Search"


def test_check_similarity_is_the_cosine(db, embedder):
    question = "attention for vectors"
    q = embedder.embed([question])[0]
    vectors = embedder.embed([c.embedded for c in CHUNKS])
    best = np.sort(vectors @ q)[::-1][:3]
    got = [f.similarity for f in rag.search(db, embedder, question, k=3)]
    np.testing.assert_allclose(got, best, atol=1e-5)


def test_the_title_is_part_of_the_vector(db, embedder):
    """Only the title says "again"."""
    assert rag.search(db, embedder, "again", k=1)[0].chunk["title"] == "Attention Again"


def test_filters(db, embedder):
    def titles(**where):
        return {f.chunk["title"] for f in rag.search(db, embedder, "attention", 9, where)}

    assert titles(year={"gte": 2020}) == {"Graph Search", "Attention Again"}
    assert titles(year={"gte": 2020}, category="cs.CL") == {"Attention Again"}
    assert titles(category="cs.CV") == set()


@pytest.mark.parametrize("index", ["flat", "ivf", "hnsw"])
def test_any_index(embedder, index):
    db = rag.make_collection(CHUNKS, embedder.embed([c.embedded for c in CHUNKS]), index)
    assert db.info()["index"] == index
    assert rag.search(db, embedder, "graph walk", k=1)[0].chunk["title"] == "Graph Search"


def test_settings_reach_the_index(embedder):
    vectors = embedder.embed([c.embedded for c in CHUNKS])
    assert rag.make_collection(CHUNKS, vectors, "hnsw", m=5).info()["settings"]["m"] == 5
    assert rag.make_collection(CHUNKS, vectors, "flat", storage="int8").index.storage == "int8"


def test_wrong_input(db, embedder):
    with pytest.raises(ValueError, match="3 chunks but 2 vectors"):
        rag.make_collection(CHUNKS[:3], np.ones((2, DIM)))
    for question in ("", "  \n"):
        with pytest.raises(ValueError, match="question is empty"):
            rag.search(db, embedder, question)
    with pytest.raises(ValueError, match="at most 256"):
        rag.search(db, embedder, "why " * 300)


# --- the command ---------------------------------------------------------------------------------------


def test_the_command(embedder, model, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rag, "load", lambda: PAPERS)
    monkeypatch.setattr(rag, "token_counter", lambda: words)
    monkeypatch.setattr(rag.Embedder, "minilm", lambda: embedder)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["index", "--collection", str(tmp_path / "new" / "c"), *args])
        rag.main()
        return capsys.readouterr().out

    out = run("--ask", "attention translation", "-k", "1")
    assert "1. Attention Networks  [cs.CL, 2017]" in out
    assert "https://arxiv.org/abs/1706.00001v1" in out
    made = len(model.shapes)
    assert "chunks" not in run()  # it is there already
    assert len(model.shapes) == made
    assert "1. Attention Again" in run("--ask", "again", "-k", "1")  # only its title says "again"
    out = run("--ask", "attention", "--since", "2020", "--category", "cs.CL")
    assert "Attention Again" in out and "2. " not in out
    assert "embedded after" in run("--again")
    assert len(VectorForge.load(tmp_path / "new" / "c")) > 0
    with pytest.raises(SystemExit, match="Error: the question is empty"):
        run("--ask", " ")
    monkeypatch.setattr(rag, "load", lambda: (_ for _ in ()).throw(FileNotFoundError("no corpus")))
    with pytest.raises(SystemExit, match="Error: no corpus"):
        run("--again")


# --- the real model, on computers that have it -------------------------------------------------------------


def test_check_the_real_model_if_it_is_here(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    for file in ("model.safetensors", "tokenizer.json"):
        if not isinstance(hub.try_to_load_from_cache(MODEL, file, revision=REVISION), str):
            pytest.skip("MiniLM was not downloaded")
    real = Embedder.minilm()
    texts = [
        "How do neural networks translate languages?",
        "Machine translation with deep learning",
        "The recipe needs two eggs and some butter. " * 9,
    ]
    together, alone = real.embed(texts), np.vstack([real.embed([t]) for t in texts])
    np.testing.assert_allclose(together, alone, atol=1e-5)  # the padding changes nothing
    similar = together @ together.T
    assert similar[0, 1] > 0.5
    assert similar[0, 2] < 0.2
