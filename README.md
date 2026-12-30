# VectorForge

A vector search engine built from scratch with NumPy, for the VectorForge challenge of ACM IITR.

It stores vectors (lists of numbers that stand for texts, images, ...) and finds the ones nearest to a query. All
distances, k-means, indexes and codes are written in this repository. No library for search or clustering is used.
Numba, which is optional, only compiles our own loops.

- **Six indexes:** brute force, IVF, HNSW, LSH, Product Quantization, and IVF-PQ with re-ranking
- **Three metrics:** squared Euclidean (`l2`), `cosine` and `dot`. A smaller distance always means more similar.
- **Vectors as float32 or int8,** in memory or read from the disk
- **Insert and delete at any time, filter by metadata, save and load** (no pickle), search with several threads
- **Three ways to use it:** the command line, Python, and a REST API

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/aryanagrawal252007-lang/VectorForge.git
cd VectorForge
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[fast,api]"       # fast: Numba, for a much faster HNSW. api: the server
```

## A tour of the command line

A collection is a folder. First a place for this tour, and some data: 10,000 vectors in 100 clusters, each with a year and a topic.

```bash
mkdir ../vectorforge-demo && cd ../vectorforge-demo
python -c "
import json
import numpy as np
from vectorforge.datasets import make_clustered

data = make_clustered(10_000, 128, n_queries=1)
np.save('vectors.npy', data.vectors)
np.save('query.npy', data.queries[0])
with open('meta.jsonl', 'w') as file:
    for i in range(10_000):
        print(json.dumps({'year': 2015 + i % 10, 'topic': ['math', 'physics'][i % 2]}), file=file)
"
```

**Create, insert, search.** A new collection is searched by brute force, which is exact.

```bash
vectorforge create papers --dim 128 --metric cosine
vectorforge insert papers vectors.npy --metadata meta.jsonl
vectorforge search papers --query-file query.npy -k 5
vectorforge search papers --query-file query.npy -k 5 --where '{"topic": "math", "year": {"gte": 2020}}'
```

**Build a faster index** over the same vectors. `--set` gives it settings, `--to` writes it to a folder of its own.

```bash
vectorforge build papers --index hnsw --set m=16
vectorforge search papers --query-file query.npy --set ef_search=200
vectorforge build papers --index ivfpq --to papers-small
```

**Delete, look, compare.** `bench` measures all indexes on synthetic data and needs no files.

```bash
vectorforge delete papers 3 17
vectorforge info papers
OPENBLAS_NUM_THREADS=1 vectorforge bench --n 10000
```

`vectorforge --help` lists the commands, and `vectorforge build --help` the options of one of them. Good to know:

- Every command that changes a collection writes its whole folder again, so insert many vectors at a time.
- Only one command may change a collection at a time.
- The very first HNSW build takes about 5 seconds longer, because Numba compiles our code once and keeps the result.
- `pq`, `ivfpq` and `storage=int8` keep rounded vectors only, and nothing else can be built from those. Use `--to` to keep the
  exact ones.

## The REST API

A command loads the collection every time. A server loads it once and then answers many requests:

```bash
OPENBLAS_NUM_THREADS=1 vectorforge serve --data .
```

`--data` is the folder that holds the collections, here the one from the tour. Then open http://127.0.0.1:8000/docs, where every request can
be tried (the page needs the internet for its design). Or use a second terminal:

```bash
curl http://127.0.0.1:8000/collections/papers
curl http://127.0.0.1:8000/collections -H 'Content-Type: application/json' -d '{"name": "small", "dim": 3}'
curl http://127.0.0.1:8000/collections/small/vectors -H 'Content-Type: application/json' \
  -d '{"vectors": [[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]], "metadata": [{"year": 2021}, {"year": 2023}]}'
curl http://127.0.0.1:8000/collections/small/search -H 'Content-Type: application/json' \
  -d '{"vector": [0.1, 0.2, 0.3], "k": 5, "where": {"year": {"gte": 2020}}}'
curl -X POST http://127.0.0.1:8000/collections/small/save
```

| request | what it does |
|---|---|
| `GET /collections`, `POST /collections` | list them, create one |
| `GET /collections/{name}` | what it holds, and whether it has unsaved changes |
| `POST /collections/{name}/vectors` | insert up to 1,000 vectors, with ids and metadata if wanted |
| `POST /collections/{name}/delete` | delete vectors by id |
| `POST /collections/{name}/search` | the k nearest (k up to 1,000), with a filter if wanted |
| `POST /collections/{name}/build` | put the vectors behind another index; searches go on meanwhile |
| `POST /collections/{name}/save` | write the collection to the disk |

- **Changes are only in memory until `save`.** When the server stops, it names the collections with unsaved changes.
- During a build, changes get the answer 503 "try again later".
- It has no passwords, so it listens on your own computer only.
- Do not change a collection with the command line while the server has it open.
- The very first start takes about 15 seconds, because Numba compiles our code once and keeps the result.

## From Python

```python
import numpy as np
from vectorforge.engine import VectorForge

vectors = np.random.default_rng(0).standard_normal((1000, 64), dtype=np.float32)

db = VectorForge.create(dim=64, metric="cosine")
db.insert(np.arange(1000), vectors, metadata=[{"even": i % 2 == 0} for i in range(1000)])
db.build("hnsw", m=16)
for hit in db.search(vectors[7], k=3, where={"even": False}):
    print(hit.id, hit.distance)
db.save("my-collection")
db = VectorForge.load("my-collection")
```

## The papers for the question-answering app

The app in `apps/rag` (in progress) answers questions from machine learning papers. This downloads their titles and abstracts from arXiv into
`data/arxiv.jsonl`, and shows how many there are per year and topic, and three of them to read:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux: else pip adds NVIDIA's large packages
pip install -e ".[fast,api,rag]"
python -m apps.rag.corpus --show 3
```

It takes about 4 minutes, because arXiv allows one request every three seconds. If it is interrupted, the same command goes on where it stopped.
`apps/rag/arxiv_ids.txt` lists the papers with their versions, so everybody gets the same ones.

The next command cuts them into 7,555 chunks, pieces of text that the embedding model can read whole, and prints two papers with their chunks:

```bash
python -m apps.rag.chunking --show 2
```

Then MiniLM, a small pretrained model, turns each chunk into a vector of 384 numbers, and VectorForge stores them in an HNSW index. The first run downloads the model (91 MB) and
takes about 4 minutes. After that, questions are answered from the folder `data/papers`:

```bash
python -m apps.rag.index --ask "self-attention in transformer networks"
python -m apps.rag.index --ask "reducing hallucinations of language models" --since 2024 -k 3
```

## Which index?

100,000 clustered vectors of 128 numbers, k = 10, one query at a time, one thread, on a laptop (Intel i7-1360P):

| index | recall@10 | ms per query | memory | good for |
|---|---:|---:|---:|---|
| `flat` | 1.000 | 2.81 | 64 MB | exact answers, small collections |
| `flat`, int8 | 0.970 | 1.15 | 26 MB | the same with less memory |
| `ivf` (256 cells, nprobe 4) | 1.000 | 0.26 | 66 MB | quick to build, few settings |
| `ivf`, int8 | 0.970 | 0.19 | 27 MB | speed and memory |
| `hnsw` (ef_search 50) | 0.957 | 0.12 | 79 MB | the fastest searches |
| `hnsw` (ef_search 200) | 0.998 | 0.22 | 79 MB | fast, and almost exact |
| `lsh` | 0.980 | 0.35 | 77 MB | the quickest build after `flat` |
| `pq` (16 bytes per vector) | 0.070 | 0.87 | 15 MB | only as a first step before exact distances |
| `ivfpq` (256 cells, nprobe 4) | 0.969 | 0.19 | 30 MB | vectors that do not fit into memory (`mmap`) |

Clustered data is kind to indexes: on random vectors all approximate ones do worse. [EXPERIMENTS.md](EXPERIMENTS.md) has every measurement,
also those, with the command to repeat it. [DESIGN.md](DESIGN.md) explains how each part works and why it was built that way.

## Tests and benchmarks

```bash
cd ../VectorForge
pip install -e ".[dev,bench]"
ruff check .
pytest
python benchmarks/bench_ivf_pq.py --quick
```

The tests take a few minutes. Without `--quick` a benchmark uses the full sizes, takes several minutes and replaces its files in `benchmarks/results/`.
