# VectorForge design notes

Each design decision, why we made it, and what we chose not to do. Newest decisions go at the
bottom of their section.

## Packaging (step 3)

- **`pyproject.toml` with setuptools.** One plain-data config file, the current Python standard
  (PEP 621). setuptools is the most widely used build tool; version 64+ supports editable
  installs from `pyproject.toml` alone (PEP 660). *Not chosen:* `setup.py` (an executable script,
  the older way), Poetry / uv / hatch (an extra tool to learn and explain).
- **Editable install (`pip install -e ".[dev]"`).** Puts a pointer to the source folder in the
  venv's `site-packages`, so `import vectorforge` works from any folder (tests, benchmarks,
  scripts) and edits take effect without reinstalling. *Not chosen:* `sys.path` hacks or
  `PYTHONPATH` (fragile, machine-specific), pytest's `pythonpath` setting (fixes tests only).
- **Flat layout (`vectorforge/` at the repo root).** Simple and matches the planned project layout. *Not chosen:*
  `src/` layout; it guards against importing an un-installed copy, but the editable install
  already covers that for us.
- **Minimal dependencies.** The engine needs only NumPy at runtime; pytest is an optional `dev`
  extra. This shows the indexing and search code is our own.
  - `pyproject.toml` gives loose ranges (`numpy>=2.0`): what the library needs to work.
  - `requirements.txt` pins exact versions (`numpy==2.5.5`): how to reproduce my environment.
  - NumPy 2.0 is the minimum because it changed how float32 mixes with other number types
    (NEP 50), and the engine stores all vectors as float32.

## Tooling and CI (step 4)

- **Ruff as the only linter.** Static analysis catches bugs without running the code (unused
  imports, undefined names, mutable default arguments). Ruff 0.17's defaults already cover
  ~400 bug-focused rules; we add the full `B` (bugbear), `I` (import order), `UP` (modern
  syntax) and `NPY` (NumPy) groups. `NPY002` matters most: it bans the global
  `np.random.seed()` / `np.random.rand()` in favour of `np.random.default_rng(seed)`, so every
  random dataset is reproducible from its own seed. *Not chosen:* flake8 + isort + black (three
  tools for one job), pylint (slow, noisy), mypy (useful later, but needs type hints everywhere).
- **Ruff pinned exactly (`ruff==0.17.8`), pytest by range (`pytest>=8`).** A new ruff release
  can add rules and turn CI red with no code change; a new pytest cannot fail passing tests.
  We upgrade ruff on purpose, not by accident.
- **GitHub Actions on every push and pull request.** A fresh Ubuntu machine installs only what
  `pyproject.toml` declares, then runs `ruff check .` and `pytest`; the exit codes decide pass
  or fail. This proves the code works on a clean machine and that no undeclared library (e.g.
  a forbidden one) is used. *Not chosen:* pre-commit hooks alone (they only run on my machine).
- **Python matrix 3.11 and 3.14.** 3.11 is the oldest we promise (`requires-python`), 3.14 is
  what I develop on. NumPy 2.5 needs Python 3.12+, so on 3.11 pip installs an older NumPy 2.x:
  the loose `numpy>=2.0` range is what makes that possible. Consequence: the exact pins in
  `requirements.txt` only install on 3.12+, so install instructions use `pip install -e ".[dev]"`.
- **One smoke test from the start.** pytest exits with code 5 when it finds no tests, which CI
  treats as failure. `tests/test_package.py` checks the package imports and was installed by pip.

## Distance metrics (step 5)

`vectorforge/metrics.py`: `l2_norms`, `normalize`, `dot_product`, `cosine_similarity`,
`squared_euclidean`, `distance(q, X, metric)` with metric `"l2"`, `"cosine"` or `"dot"`.

- **One query or a batch, same code.** `q @ X.T` maps (D,) -> (N,) and (Q, D) -> (Q, N); a
  batch of queries is one BLAS matrix multiply (SIMD, cache blocking, several cores) instead of
  Q separate passes. Time O(QND), memory O(QN) for the result.
- **Squared Euclidean via the expansion** ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2. The middle
  term is the same matrix multiply; ||x||^2 can be precomputed once per vector (`x_sq_norms`).
  Computing q - x directly would need a (Q, N, D) temporary: 51.2 GB for 100 queries against
  1M x 128 in float32, versus 0.4 GB for the (Q, N) result. Squared, because the square root
  does not change the ranking.
- **Known precision limit.** In float32 (~7 significant digits) the expansion subtracts nearly
  equal large numbers (catastrophic cancellation). Measured: vectors with values ~1000 have
  ||x||^2 ~ 1.3e8, where float32 steps by 8.0, so near-duplicates with true distance ~0.01 came
  out as -16 ... 8. We clip at 0 so distances are never negative, but such near-duplicates tie
  and cannot be ordered. Harmless for normalised embeddings (error ~1e-7). If it ever matters:
  recompute only the final top-K with the direct formula.
- **Cosine without copying X.** (q . x) / (||q|| ||x||) on the (Q, N) result instead of
  normalising X on every call (an N x D copy). Clipped to [-1, 1] so 1 - cos is never negative.
  (The vector store will normalise once at insert, so cosine search becomes a dot product.)
- **Zero vectors score 0, never NaN.** A zero vector has no direction; 0/0 = NaN would silently
  break every sort and top-K because all comparisons with NaN are false. `normalize` leaves it as
  zeros and `cosine_similarity` returns 0 for any pair involving it.
- **float32 throughout, in-place arithmetic.** Inputs are converted with `np.asarray` (no copy
  when already float32). Formulas update one (Q, N) array in place (`*=`, `out=`) instead of
  creating a new array per operator.
- **Shape errors fail loudly.** Mismatched D or a non-matrix X raises `ValueError` before any
  maths, instead of a confusing broadcast error or, worse, a silently wrong broadcast.
- **Tests:** every function against slow float64 Python loops (`np.allclose`, tolerance 1e-4),
  for one query and a batch; the hand-worked 2-D example; cos = 1 / 0 / -1. Each protection was
  checked by deleting it and watching its test fail.
  *Not chosen:* Python loops in the engine (interpreter overhead per multiply),
  `np.linalg.norm(q - X)` (same temporary + needless square roots), scipy / scikit-learn
  distance functions (forbidden), float64 (2x memory, precision ranking does not need).

## Score convention (step 6)

**Every score in VectorForge is a distance: smaller = more similar.** `distance(q, X, metric)`
is the single place where a metric becomes a score:

| metric   | score          | range       | best |
|----------|----------------|-------------|------|
| `l2`     | ‖q − x‖²       | [0, ∞)      | 0    |
| `cosine` | 1 − cos(q, x)  | [0, 2]      | 0    |
| `dot`    | −(q · x)       | (−∞, ∞)     | most negative |

- **Why one convention.** Similarities (dot, cosine) are bigger-is-better, distances are
  smaller-is-better. Mixing them fails silently: for q = (1, 0), a near vector (0.9, 0.1) and an
  opposite one (−1, 0), `argmin` of cosine *similarity* picks the opposite vector. With one rule,
  top-K, IVF probing and HNSW heaps all share the same "smallest first" code.
- **Why the conversions are safe.** 1 − s and −s are monotonic decreasing, so they reverse the
  order exactly and keep the same winner; skipping √ in L2 keeps the order too. Cost O(QN),
  negligible next to the O(QND) matrix multiply.
- **Why these conversions.** 1 − cos is never negative and 0 means "same direction", so it reads
  like a distance (the angle arccos(cos) gives the same order but costs more). −dot is the
  simplest order-reversing map; 1/dot would break at zero and for negative values.
- **L2 and cosine agree on unit vectors.** ‖q − x‖² = 1 − 2 cos + 1 = 2 (1 − cos), so on normalised
  embeddings both metrics produce identical rankings.
- **Dot is not a true distance (MIPS).** A vector need not be nearest to itself: for q = (1, 0),
  x = (2, 0) beats the identical (1, 0). Indexes that assume "close = similar" can do worse with
  raw dot; for RAG we normalise, which makes dot equal to cosine.
- **Tests:** `argmin` finds a planted best vector for all three metrics (one query and a batch);
  winners match the slow float64 references; the 2 (1 − cos) identity; the MIPS behaviour.
  Breaking either conversion fails 4–5 tests.
  *Not chosen:* bigger-is-better everywhere (papers for k-means and HNSW use smallest-is-closest),
  a per-metric "direction" flag passed to every index (each caller must remember it: the same bug).

## Vector store (step 7)

`vectorforge/store.py`: `VectorStore(dim, metric="l2", initial_capacity=1024)` with `add`,
`add_batch`, `row_of`, `get`, `len`, `in`, and read-only views `vectors`, `sq_norms`, `row_to_id`.

- **One contiguous (N, D) float32 matrix.** Search is one BLAS matrix multiply over all rows,
  which needs the vectors side by side in memory. *Not chosen:* a Python list of arrays (an O(ND)
  `np.stack` copy on every query).
- **Capacity doubles when full.** NumPy arrays cannot grow in place; doubling keeps total copying
  under 2N rows, i.e. amortised O(1) per insert. Measured (D = 128): copying everything on every
  insert (`np.vstack`) took 0.54 / 2.70 / 13.55 s for 5K / 10K / 20K inserts (quadratic), doubling
  took 0.004 / 0.005 / 0.035 s. Cost: up to 2x memory right after a resize. One big batch grows
  straight to the size it needs (`max(2 x capacity, needed)`), so bulk loads have no spare room.
  *Not chosen:* growth x1.5 (less spare memory, more copies; both amortised O(1)), fixed
  pre-allocation (needs N in advance), a list of fixed-size chunks (no big copies, but every search
  would loop over chunks instead of one BLAS call).
- **float32.** 1M x 384 MiniLM vectors = 1.54 GB (3.07 GB in float64); SIFT1M = 0.51 GB.
- **User ids separate from rows.** Ids are non-negative integers chosen by the user; rows are
  positions in the matrix. `id_to_row` is a dict (hash table, O(1) average lookup, ~95-115 B per
  entry including its key and value int objects: 106 MB per 1M, measured with tracemalloc in
  step 11; an earlier note said 74 B); `row_to_id` is an int64 array (8 MB per 1M) so K result rows become ids
  in one NumPy step. Rows can move during compaction (step 21) without changing anyone's ids.
  -1 is reserved for "no result". Integer ids save as `.npy` without pickle (step 20); text keys
  can map to integer ids in the metadata table (step 22).
- **Work done once at insert.** Cosine stores normalise vectors (cosine search becomes a dot
  product); every store keeps ||x||^2 per row, computed by the same `squared_norms` function that
  `squared_euclidean` uses, so passing `x_sq_norms=store.sq_norms` gives bit-identical distances.
  A cosine store returns unit vectors from `get` (*not chosen:* keeping originals too, 2x memory).
- **Atomic, validated batches.** Every check runs before anything is written: shape (B, D), one
  integer id per vector, ids non-negative, no duplicates inside the batch or with stored ids, no
  NaN/inf (one NaN vector would poison every search). A bad id at the end of a batch leaves the
  store exactly as it was. `add` is `add_batch` with one vector, so they cannot disagree.
- **Read-only views.** `vectors`, `sq_norms`, `row_to_id` are views of the filled rows (no copy),
  marked read-only so an index cannot corrupt stored data. A resize moves the data, so callers
  ask for the view again instead of keeping an old one.
- **Tests:** 10K one-by-one inserts (starting at capacity 1, 14 doublings) equal one batch insert,
  bit for bit, for all three metrics; capacities 1, 2, 4, 4, 8, ...; every kind of bad input is
  rejected atomically; ids round-trip. Breaking doubling, cosine normalisation, the duplicate check
  or the read-only flag each fails its test (with copy-on-every-insert the suite ran 2.6x slower).

## Top-K selection (step 8)

`vectorforge/topk.py`: `topk(scores, k) -> (indices, values)`, the k smallest scores sorted
ascending; (N,) -> (k',), (Q, N) -> (Q, k'), k' = min(k, N).

- **Partition, then sort only K.** `np.argpartition` (introselect: quickselect that falls back to
  a guaranteed pivot rule, so it stays linear) moves the k smallest to the front in O(N), but in no
  guaranteed order; we then sort just those k, O(k log k). Total O(N + k log k) per row instead of
  O(N log N). Measured: ~9x faster than `argsort` at 100K-1M scores (EXPERIMENTS.md E1).
- **Never trust argpartition's order.** NumPy 2.5 often returns the front already sorted for small
  k, but not always (unordered at N = 100K, k = 100) and it is not documented. A test replaces
  `np.argpartition` with one that shuffles the front (still a valid partition) and checks `topk`.
  Before that test existed, deleting the final sort passed every test.
- **Deterministic ties: lower index wins** (the same as a stable full sort). Duplicate vectors give
  equal distances, and brute-force ground truth must not change between runs or NumPy versions.
  argpartition picks among tied values arbitrarily (measured: different picks from a stable sort
  on 1,000 scores with 50 distinct values), so one O(N) pass counts the boundary value; only rows
  where a tied index was dropped are rebuilt. Cost: 1.2-1.6x the time of argpartition alone.
- **Small-N fast path (N <= 1,024): one stable sort.** The partition path has ~40 µs fixed cost from
  about a dozen small NumPy calls, so at N = 1K it was 2x slower than `argsort`. Stable sort wins
  below ~1-2K scores (measured 27 vs 50 µs at 1,000; 86 vs 51 µs at 2,000), so small rows use it:
  same answer, 0.049 -> 0.031 ms at 1K. Tests use rows of 5 x 1,024 so the partition path is still
  exercised, plus a test on both sides of the threshold. A hybrid algorithm, like sorts that switch
  to a simpler method for small inputs. **Single rows only** (corrected in step 9): in a batch the
  ~40 µs is paid once for all rows, so partitioning wins from 2-3 rows on (100 rows of 1,000:
  9.9 µs/row partitioned vs 67 µs/row stable-sorted).
- **K > N returns all N, sorted** (what `argsort(scores)[:k]` gives). Padding search results to K
  with -1 is a search-API decision for step 9, not part of `topk`.
- **Batches:** a (Q, N) matrix is handled row by row in one call. argpartition returns a (Q, N)
  int64 index array: 800 MB for 100 queries x 1M scores, so large batches must be chunked (step 9).
- **Memory-bound at 1M:** the speedup stops growing between 100K and 1M (8.6x -> 8.9x); likely the
  scores (4 MB) plus indices (8 MB) leave the CPU cache. Recorded as a hypothesis, not yet verified.
- *Not chosen:* full `argsort` (O(N log N)), `heapq.nsmallest` (O(N log K) but a Python loop over N),
  `np.partition` (values only; we need indices for ids), a running size-K heap (right when scores
  arrive one by one, as in HNSW, step 16; here all N arrive at once), arbitrary tie-breaking
  (faster, but results could differ between runs).
- **Dependencies:** matplotlib is an optional `bench` extra (`pip install -e ".[dev,bench]"`), used
  only by `benchmarks/`; the engine still depends on NumPy alone.

## Index interface and FlatIndex (step 9)

`vectorforge/indexes/base.py`: abstract class `Index` with `build`, `add`, `delete`, `search`,
`search_batch`, `save`, `load` and `__len__`. `vectorforge/indexes/flat.py`:
`FlatIndex(dim, metric)`, exact brute force on a `VectorStore`.

- **One abstract interface.** Benchmarks, tests and the engine only use `Index`, so swapping
  FlatIndex for an approximate index is one line. An abstract base class (ABC) makes Python refuse
  to create an index that forgot a method. `delete` (step 21) and `save`/`load` (step 20) were
  declared from the start, so that the interface would not change later. *Not chosen:* duck typing with no base class (nothing catches a missing method).
- **Brute force = steps 5-8 in a row**: distances to all N vectors (one BLAS call), `topk`, then
  `row_to_id`. Exact, so recall is 1.0: the ground truth for every approximate index.
  O(ND) per query, which is exactly the cost approximate indexes try to avoid.
- **Reuses what the store precomputed** instead of calling `metrics.distance()`: stored ||x||^2
  for l2 (saves an O(ND) pass per query); stored unit vectors for cosine, so only the queries are
  normalised and distance = 1 - q_unit . x (saves an N x D copy per query). A test checks the
  results against `distance()` + `topk` on the original vectors.
- **Always exactly k results**, padded with id -1 and distance +inf when fewer exist (k > N now;
  later an approximate index that finds too few candidates). Batch results stay rectangular
  (Q, k); +inf sorts last so padding never looks like a neighbour. The engine (step 10) trims it.
  *Not chosen:* variable-length results (breaks the batch shape).
- **`search` is a batch of one** (one code path). **`search_batch` works in chunks** of queries,
  each one matrix multiply plus one top-k, sized so the (chunk, N) distances (4 B per score) and
  argpartition's indices (8 B per score) stay near 256 MiB (21 queries per chunk at N = 1M).
  Measured: bigger chunks are faster (100K x 384: 1.27 ms per query with chunks of 100, 4.76 with
  chunks of 1), so the default takes as many as fit. *Not chosen:* one unbounded (Q, N) matrix.
- **`build` is atomic**: the new store is filled first and only then replaces the old one.
- **Batch and single searches agree on ids, not on the last bits of distances.** BLAS sums the
  same products in a different order for a 1-query and a 7-query multiply (different kernels and
  blocking), and float addition is not associative, so distances can differ by ~1e-6. Tests
  compare ids exactly and distances with a float32 tolerance. In a near-tie closer than ~1e-6 the
  order could flip; ground truth for recall (step 11) must be computed one consistent way.
- **Curse of dimensionality.** Measured on 10K uniform random points: the farthest point is 200x
  farther than the nearest at D = 2, 2.2x at D = 32, 1.2x at D = 384. Tree indexes that skip
  far-away regions cannot skip anything when all points are about equally far, so exact methods
  degrade to brute force in high dimensions; this is why IVF and HNSW are approximate.
- **Benchmarks pin BLAS to one thread.** OpenBLAS's default of 16 threads made small multiplies
  up to 15x slower on this laptop (1K x 384: 5.77 ms vs 0.39 ms with 4 threads) and would make
  brute force look like "more cores" rather than "a different algorithm" next to single-threaded
  Python indexes. Thread scaling is measured on purpose in step 23. (EXPERIMENTS.md E2.)
- **Measured baseline** (E2): at 100K x 128, 250 queries/s one at a time and 848 batched; single
  queries at 100K x 384 are memory-bound (154 MB of vectors read in 11.4 ms).

## Engine facade and first CLI command (step 10)

`vectorforge/engine.py`: `VectorForge` (`create`, `insert`, `search`) and `Hit(id, distance)`.
`vectorforge/cli.py`: `vectorforge search` (Typer). The other commands came with step 28, and since then it searches a saved
collection and no longer a `.npy` file.

- **One front door (facade).** The CLI, the REST API (step 29) and the RAG app (step 32) use
  only `VectorForge`; it owns an `Index` and hides the store, metrics and top-k behind three
  methods. Switching index is one string, `VectorForge.create(dim, index="hnsw")`, looked up in
  the `INDEXES` registry (`{"flat": FlatIndex}`; each new index adds one line). An unknown name
  lists the valid ones. `__init__` takes any ready-made `Index`, so tests can inject one.
- **`dim` and `metric` are part of the `Index` interface** (abstract properties), so the engine
  can rely on every index having them.
- **Padding for machines, trimming for people.** Indexes return exactly k results padded with
  (-1, +inf) so batches stay rectangular; `VectorForge.search` drops the padding and returns a
  list of `Hit` NamedTuples (plain Python `int`/`float`: printable and JSON-ready for the API).
  Fewer than k hits means the collection holds fewer than k vectors. Cost: O(k) per search on
  top of the index. *Not chosen:* returning the raw arrays (callers would each have to know
  about the -1 padding).
- **`insert` accepts one vector or a batch** and leaves every check to the store, so there is
  one source of truth for validation and a bad batch still changes nothing.
- **The CLI prints distances, not similarities**, with a header naming what the number is
  ("squared Euclidean", "1 - cosine", "minus dot product"), so the whole project keeps one
  smaller-is-closer convention.
- **CLI safety and errors.** `.npy` files are loaded with `allow_pickle=False`: an object array
  is stored with pickle, and unpickling can run arbitrary code. User mistakes (wrong query
  length, bad metric, wrong number of ids, a 1-D data file) print one `Error:` line to stderr
  and exit with code 1, never a traceback; Click's own usage errors (missing file, k < 1) exit
  with 2. Tests run the CLI in-process with Typer's `CliRunner`.
- **Typer** builds the command line from the function's type hints and generates `--help`;
  `[project.scripts]` makes `pip install` create the `vectorforge` command. *Not chosen:*
  `argparse` (standard library, about 3x the code). A callback makes `search` a sub-command
  already, so adding `create`, `insert`, `info` (step 28) does not change how it is called.

## Evaluation harness (step 11)

`vectorforge/datasets.py`: `Dataset`, `make_random`, `make_clustered`, `gaussian_mixture`.
`vectorforge/evaluation.py`: `ground_truth`, `recall_at_k`, `latency_stats`, `time_queries`,
`evaluate` (one row with `ROW_FIELDS`), `add_speedup`, `machine_info`, `save_csv`.

- **In the package, not in `benchmarks/`**, so tests can check it and the CLI `bench` command
  (step 28) can call it. `benchmarks/common.py` keeps only folder paths; plotting stays in the
  scripts (matplotlib is not an engine dependency).
- **A `Dataset` is vectors + queries + metric**, like the ann-benchmarks files
  ("sift-128-euclidean"). Arrays are copied to float32 and made read-only, and the dataclass is
  frozen, because cached ground truth must keep matching the data. Real datasets will be
  `Dataset`s too (step 39).
- **Two synthetic kinds.** Random Gaussian (no structure, worst case for approximate indexes)
  and a Gaussian mixture: 100 centres ~ N(0, I), points = centre + spread * noise (spread 0.5).
  Measured: the nearest neighbour is 2.4-2.7x closer than a typical point on clustered data,
  1.2-1.3x on random (E3), so the two really differ. Queries are fresh samples, never copies
  of stored vectors (a copy finds itself at distance 0 and inflates recall). Own generators:
  sklearn's `make_blobs` is forbidden.
- **Ground truth is computed independently of FlatIndex**: `metrics.distance` + a full stable
  sort (ties: lower row first), in chunks of ~256 MiB. So "FlatIndex recall = 1.0" checks
  FlatIndex against a second implementation, not against itself. Top 100 per query are kept,
  enough for recall@1, @10 and @100.
- **Ground truth is cached, keyed by a SHA-256 of the data bytes** (+ metric, k, shapes), in
  `.cache/ground_truth/gt-<key>.npz` (git-ignored, no pickle). Measured: 15 s to compute at
  100K x 128 for 1,000 queries, 56 ms to load. *Not chosen:* a key from parameters
  ("clustered-n100000-seed0"), which would silently serve a stale answer after a generator
  change. Writes go to a temporary file and are renamed (`os.replace` is atomic), so an
  interrupted run cannot leave a truncated file that later runs would trust.
- **Recall@K = |true top-K ∩ found top-K| / K**, mean over queries, order ignored. It counts
  how many *true* ids were found, so an index returning one id twice cannot score above 1;
  padding (-1) is never a hit; when N < K the denominator is N. Broadcast comparison,
  O(Q K^2). *Limitation:* an exact tie at the K-th place can mark an equally good answer as a
  miss (rare with float data).
- **Each recall@K comes from its own search with that K**: an approximate index asked for 100
  neighbours explores more, so its first 10 would flatter recall@10.
- **Latency = one query at a time with `time.perf_counter`** after a warm-up; mean and p95
  (a mean hides a slow tail: 90 queries at 1 ms + 10 at 10 ms give mean 1.9 ms, p95 10 ms).
  Batch QPS is reported separately. Speedup = brute-force mean latency / index mean latency,
  same dataset, metric and k, and is only quoted next to recall.
- **`nbytes` is part of the `Index` interface**: memory each index holds, for the memory vs
  recall plots. FlatIndex reports its store: arrays at full capacity plus the id dict,
  estimated as `sys.getsizeof(dict)` + 64 B per entry (two int objects, 28 B each, rounded up
  to 32 B by Python's allocator); within 1% of tracemalloc at 10K, 100K and 1M ids.

## k-means (step 12)

`vectorforge/indexes/kmeans.py`: `kmeans(X, k, *, init, max_iter, tol, sample_size, seed)`
returns `KMeansResult` (centroids, labels, inertia, n_iter, converged, inertia_history); the steps
`assign`, `update_centroids`, `kmeans_plusplus`, `random_init` are public so tests and later
steps can use them. Used by IVF (step 13) and PQ (step 26).

- **Lloyd's algorithm**: assign every point to its nearest centroid, move every centroid to its
  points' mean, repeat. Neither step can raise inertia (nearest centroid; the mean minimises the
  sum of squared distances), so it always stops, at a local minimum. A test asserts the inertia
  history never rises (allowing one part in a million: in float32 two nearly equidistant
  centroids can be compared wrongly) and that a converged result is a fixed point.
- **Seeding: greedy k-means++ by default.** Plain k-means++ (draw the next seed with probability
  proportional to D^2) was the plan, but measured in 128-D its seeds covered only 79 of 100 true
  clusters, and on three 2-D blobs 3 of 200 runs got stuck with two centroids in one blob. Greedy
  k-means++ (scikit-learn's default) draws 2 + ln k candidates per step and keeps the one that
  lowers total D^2 most: seeds covering 97 of 100 clusters and 0 of 200 stuck runs, final
  inertia 1.07x ideal vs 1.40x. Candidates
  are scored in one (trials, N) BLAS call, so seeding costs ~3x, not 7x. `init="k-means++"` and
  `"random"` stay available (E4 compares all three). *Not chosen:* several full restarts
  (`n_init`), which multiply the whole run instead of only the seeding.
- **Roulette-wheel sampling**: cumulative sum of D^2, then `searchsorted` of a uniform number in
  [0, total); point j is drawn with probability D^2_j / total. A chosen seed's D^2 is set to
  exactly 0, so float32 noise cannot pick it twice.
- **Assignment reuses `squared_euclidean`** (one BLAS multiply per chunk, centroid norms computed
  once) in chunks of ~256 MiB, so 1M x 1,024 never needs a 4 GB matrix. Ties go to the lower
  centroid.
- **Update: sort by cluster, then sum each contiguous block in float64.** Measured at 100K x 128,
  k = 256: 34 ms and exact, against 804 ms for `np.add.at` (row by row inside), 130-180 ms for
  one-hot matmul, `reduceat` or per-column `bincount`. `sums[labels] += X` is wrong: with repeated
  labels only the last write lands (a test checks every mean against a plain loop).
- **Empty cluster**: moved onto the point farthest from its own centroid. That point's cost drops
  to 0 and no other point gets worse, so inertia still cannot rise. (The mean of no points is 0/0.)
- **Stopping**: no label changed, or inertia improved by less than `tol` = 1e-4 relative, or
  `max_iter` = 25 (FAISS's default). `converged` says which.
- **Training on a sample** (`sample_size`): Lloyd runs on m random rows, then all N rows are
  assigned once, so `labels` and `inertia` always cover all of X. A centroid is a mean, whose error
  shrinks like 1/sqrt(points); measured, 39 points per centroid cost 1.9% inertia for 9.9x less
  time (E4).
- **L2 only**: k-means minimises squared Euclidean distance. Cosine IVF will cluster unit vectors.
- *Not chosen:* scikit-learn `KMeans` (forbidden); Elkan's triangle-inequality speed-up (O(Nk)
  extra memory); mini-batch k-means (noisier; a sample already gives most of its speed).

## IVF index (step 13)

`vectorforge/indexes/ivf.py`: `IVFIndex(dim, metric="l2", nlist=None, nprobe=8, *, train_size=None,
seed=0)`, the first approximate index. k-means puts every vector into the cell of its nearest
centroid (its Voronoi cell); a search ranks the nlist centroids and scans only the nprobe nearest
cells, exactly. `probe(queries, nprobe)` returns those cells; `cell_ids(c)` and `cell_sizes`
show what each cell holds.

- **Cost model and nlist = sqrt(N).** A query costs nlist x D (rank the centroids) +
  nprobe x N/nlist x D (scan the cells); with nprobe = 1 this is smallest at nlist = sqrt(N). So
  `nlist=None` means round(sqrt(N)) at build time (316 at 100K).
- **The border problem.** A true neighbour just across a cell border is missed unless its cell is
  probed too: nprobe trades recall for speed. A 2-D test reproduces it (two "plus" shapes centred
  on (0, 0) and (4, 0), query (1.9, 0), true neighbour (2.5, 0) in the other cell): nprobe 1
  misses it, nprobe 2 finds it. The plus shapes were chosen after a first set of 8 points let
  k-means stop in a local minimum that moved the border in 7 of 10 seeds.
- **Same rule for cells and probes.** A vector's cell is the centroid with the smallest distance
  under the index's own metric, and probes rank centroids by that same distance:
  - l2: the k-means labels themselves.
  - cosine: k-means on the unit vectors, then normalised centroids, cells by 1 - cosine.
  - dot: cells by the largest inner product with the centroid (FAISS does the same). Not a true
    distance, so no border guarantee; measured later.
  *Not chosen:* the extra-dimension trick that turns inner-product search into L2 search.
- **Inverted lists as two arrays.** `order` = all rows sorted by cell (stable, so ascending inside
  a cell) and `offsets`, with cell c = `order[offsets[c]:offsets[c + 1]]`. That is 16 B per vector
  (cell label + sorted row) instead of nlist small arrays. The vectors stay in the VectorStore.
- **The candidate rows are sorted before scanning,** so ties go to the lower row as in FlatIndex:
  with nprobe = nlist the ids are exactly FlatIndex's, ties included. A test puts two equally
  distant vectors in different cells, with the higher row's cell probed first; without the sort
  it fails.
- **Training**: `kmeans` (greedy k-means++) on at most 256 points per cell (FAISS's
  `max_points_per_centroid`; E4: a sample costs < 1% inertia), then every vector is assigned.
- **`nprobe`** is a property and can be passed per call (`search(q, k, nprobe=4)`). It is capped
  at nlist. Changing it needs no rebuild, so sweeps build once (`evaluation.build_index` + `measure`).
- **`add` needs trained cells.** It assigns new vectors to the existing cells without retraining
  (fine while new data looks like the training data); before `build` it raises. So a collection
  starts as brute force and becomes an IVF with `VectorForge.build` (step 28).
- **search_batch**: ranking the cells is one (Q x nlist) matrix multiply for the whole batch;
  scanning is one query at a time, because each query scans different cells.
- **Shared distance code.** `store_distances(queries, vectors, sq_norms, metric)` (moved out of
  FlatIndex) scores vectors prepared the VectorStore way (unit length for cosine, norms for l2):
  the whole store for FlatIndex, the probed rows and the centroids for IVF.

**Check at 100K x 128, nlist 316** (`python benchmarks/bench_ivf.py`, 1,000 queries, BLAS 1
thread): nprobe = nlist gave FlatIndex's ids. The smallest nprobe with recall@10 >= 0.95 is **4 on
clustered data** (1.3% of the cells, recall@10 0.993). There, one query at a time takes 0.24 ms
against 2.85 ms for brute force: **11.7x faster for single queries**. Batched, the gap is
smaller, **about 3.9x** (5,019 vs 1,291 QPS): FlatIndex answers a batch with one matrix multiply,
while IVF still scans query by query. On **random data it is 229** (72.5% of the cells), where IVF
is **roughly 3.5-5x slower** than brute force: 14.08 ms per query in the benchmark run, 10.08 ms
when remeasured on 200 queries (the benchmark's p95 there was 30 ms, twice its mean: a sign of
slow outliers; these large-nprobe timings are noisy on this laptop).
Random 128-D data has no structure for cells to exploit (relative contrast 1.2, E3): the 10 nearest
neighbours are scattered over most cells. Recall for every nprobe comes from one ranking of all
cells per query (the scan is exact, so a neighbour is found exactly when its cell is probed),
confirmed by real searches at 8 nprobe values per dataset.

**Known cost of this layout**: a scanned vector costs ~5x a brute-force one (nprobe 64 scans 20% of
the vectors in 2.7 ms, as long as FlatIndex takes for all of them: ~130 ns vs ~28 ns per vector).
Each query sorts its candidate rows and gathers them into a new array (scattered reads, one
copy), then scores the copy. At nprobe 229 the copy is 35 MiB, above the size where the memory
allocator asks the operating system for fresh pages: measured 413 page faults and 3 ms of system
time per query (of 10 ms); at nprobe 8 and 64 there are none (freed memory is reused). FAISS
stores each cell's vectors contiguously instead; the step 14 sweep measured what that could save
(below).

**Choosing nlist and nprobe (step 14 sweep, E5).** `benchmarks/bench_ivf_sweep.py` measures
nlist {64, 256, 1024} x nprobe {1-64} at 1K, 10K and 100K vectors.
- **nlist = √N stays the default.** On clustered 100K the fastest settings use 256 or 1,024 cells
  (11.5-12.6x brute force single), and √N = 316 lies between them. 64 cells are too coarse: one
  probe already scans 2,253 vectors. 1,024 cells take 15 s to train (5-6x nlist 256) and are not
  faster at recall >= 0.95: once a cell is smaller than a cluster, splitting it further barely
  shrinks the scan, while ranking the centroids costs more.
- **nprobe = 8 stays the default,** although nprobe 4 already gives recall@10 1.000 on the clustered
  data and is about twice as fast. 100 clean clusters is a best case; real embeddings overlap more,
  so the default keeps a margin until real data is measured (steps 30 and 39).
- **IVF needs structure and size.** On random 128-D data no setting reached recall@10 0.90 faster
  than brute force. At 1K vectors IVF is at most 1.4x faster on single queries and 2.5-3x slower
  batched, so small collections are better served by FlatIndex.
- **The scan is the cost to attack next.** A scanned vector costs 4-5x a brute-force one at 10K
  and 100K (gather + copy, see above). At the best clustered setting, scanning is about 70% of
  the query time, so a contiguous per-cell layout could make it about 2x faster (an estimate).
  Not done in this step; it is a separate decision.
- **Speedups depend on how they are measured.** Batched, brute force does one matrix multiply and
  gains 3.6-3.8x at 100K while IVF gains 1.2-1.5x, so IVF's batched speedups are 2-3x smaller
  (3.7-5.4x). Both are reported.

## HNSW graph storage and random levels (step 15)

`vectorforge/indexes/hnsw_graph.py`: `level_multiplier(m)`, `draw_levels(rng, n, m_l)` and
`LayeredGraph(m, capacity=1024)`, the structure HNSW (Hierarchical Navigable Small World) is built
on. It holds neighbour lists only: no vectors, no distances. Node ids are 0, 1, 2, ... in insertion
order, the same as VectorStore rows. Search (step 16) and choosing the links (step 17) come next.

- **Why layers.** A greedy walk on a graph with only short links needs many hops to cross the
  space. As in a skip list (a sorted list with sparser "express lanes" stacked on top), HNSW puts
  every node on layer 0 and fewer and fewer nodes on the layers above. Links between those sparse
  nodes are long, so a search crosses the space on the top layers and refines on layer 0.
- **Random levels: `level = floor(-ln(U) x mL)`, U uniform in (0, 1], mL = 1 / ln M.**
  P(level >= l) = P(U <= e^(-l / mL)) = M^-l, so layer l holds about N / M^l nodes and the top layer
  is about log_M N. U is `1 - rng.random()`, never 0, because ln 0 = -inf. M must be at least 2,
  because ln 1 = 0 would make mL infinite. Levels are drawn by the caller's seeded generator, so
  the graph itself has no randomness.
- **Check at 100K, seed 0:** layer sizes 100,000 / 6,227 / 402 / 32 / 2 at M = 16 (expected
  100,000 / 6,250 / 391 / 24 / 1.5), ratios 16.1, 15.5, 12.6, 16. M = 8: 12,295 / 1,589 / 195 on
  layers 1-3 (12,500 / 1,563 / 195); M = 32: 3,097 / 97 / 4 (3,125 / 98 / 3). Each size is a
  binomial count, so small layers are noisy; the test allows 5 standard deviations per layer.
- **2M links on layer 0, M above** (the paper's M_max0 = 2M). Layer 0 holds every node and does the
  final, precise search; the upper layers only navigate.
- **Entry point**: the first node to reach the highest level. A tie keeps the older node (as
  hnswlib does), so the entry point changes only about log_M N times during a build.
- **Layout: fixed-size int32 arrays.**
  - Layer 0 is `links0`, shape (capacity, 2M), padded with -1, plus a count per node.
  - Upper layers share one (rows, M) array: a node of level L owns L consecutive rows, from
    `upper_start[node]`. A level-0 node (15 of 16 at M = 16) owns none.
  - Arrays double when full, so `add_node` is O(1) amortised.
  - Reading a list is one slice, returned as a read-only view (no copy on every hop).
  - Arrays save as .npy files without pickle (step 20).
- **Memory**: (8M + 16) B per node + (4M + 4) B per upper row, 1 / (M - 1) rows per node on average.
  Measured at 100K: 85, 149 and 276 B per node for M = 8, 16 and 32. At M = 16 that adds 29% to a
  128-D float32 vector (512 B); IVF adds 16 B.
- **`set_neighbors` refuses edges that would break a search**: more than max_degree links, unknown
  ids, self-loops, repeats, and above all a neighbour that does not live on that layer (a search on
  layer 2 could otherwise step onto a node with no layer-2 list). A refused call changes nothing.
  These checks cost O(M) per call; step 19 measures whether they matter.
- *Not chosen:*
  - Python lists of lists or dicts of sets: each id becomes a 28 B Python int plus an 8 B pointer
    instead of 4 B, gathering neighbours' vectors is slow, and they cannot be saved as .npy.
  - CSR (compressed sparse row: one array of all edges plus offsets): compact, but changing one
    node's list means shifting everything after it.
  - int64 ids: twice the memory; int32 covers 2.1 billion nodes.
  - Levels chosen deterministically (for example every M-th node one layer up): they depend on
    insertion order, which an unlucky or adversarial order can exploit. Random levels give the same
    expected shape for any order.
  - A single-layer graph (NSW): searches need many more hops, and some nodes grow into hubs with
    very many links.

## HNSW layer search (step 16)

`vectorforge/indexes/hnsw.py`: `search_layer(graph, distances, entry_points, ef, layer, *,
trace=None)` returns the ef nodes nearest to the query that a walk on one layer finds, nearest
first, as (int64 node ids, float32 distances). It is the HNSW paper's Algorithm 2, and every HNSW
operation uses it: going down the upper layers (ef = 1), the final search on layer 0
(ef = ef_search) and finding a new node's neighbours (ef = ef_construction).

- **Beam search, not greedy search.** Greedy search moves to the closest neighbour while it
  improves and stops at the first local minimum. search_layer keeps the ef best nodes found so far
  (the beam) and keeps expanding the nearest unexpanded candidate, so a node a little worse than
  the best still gets expanded and can lead around a local minimum. With ef = 1 it is greedy
  search. Shown by the Check graph (6 nodes, query (0, 0), entry E): ef = 1 stops at T (distance
  8), a local minimum; ef = 2 also expands B (13), reaches N (2) and returns the true two nearest,
  for 6 distances instead of 4.
- **Two heaps and a visited set** (`heapq`, which has only min-heaps):
  - candidates C: a min-heap of (distance, node), so the nearest unexpanded node comes out first;
  - results W: at most ef nodes stored as (-distance, -node), so its top is the worst of the best,
    needed to admit a node and to decide when to stop. When W is full, `heapreplace` drops the
    worst and adds the new node in one sift: O(log ef);
  - visited: each node is scored once, and the walk ends although the graph has cycles. A refused
    neighbour is still marked visited.
  A node pushed out of W can stay in C, and an expanded node can stay in W.
- **The stop rule is a bet.** Once the nearest candidate is farther than the worst result, every
  other candidate is farther still, and a far node's neighbours are usually far too, so the search
  stops. A long edge could still lead somewhere close: this is one reason recall is below 1, and
  why a larger ef raises it. The comparison is strict, so a candidate that is itself the worst
  result is still expanded.
- **Every comparison is on (distance, node).** Equal distances go to the lower node, as in
  FlatIndex, so results never depend on the order of a neighbour list. A test reverses a list and
  gets the same answer; dropping the node from the comparison fails it.
- **What a search returns is exactly the ef nearest of the nodes it visited.** A node refused
  when W was full is worse than every node W will end with, because W's worst only improves.
  Tested on random graphs against a direct sort of the visited nodes.
- **Distances come from a function**, `distances(ids) -> (len(ids),)`. The search holds no vectors
  and knows no metric: the index passes a function over its VectorStore, tests pass hand-made
  distances, and l2, cosine and dot all work the same way. All unvisited neighbours of an expanded
  node are scored in one call (one gather of their rows), and the values become Python floats,
  which the heaps compare faster than NumPy scalars. A result of the wrong shape, such as
  `store_distances`' (1, n), is refused.
- **Entry points**: repeats are dropped; with more than ef, the best ef start W. Each must live on
  the layer searched.
- **`trace`**: an optional list that gets one `SearchStep(node, stopped, candidates, results)` per
  turn. The Check compares it with the hand-worked tables. Without it, the cost is one `if` per
  turn.
- **Complexity** (v nodes visited): O(v x D) for the distances, O(v log v) for the heaps; memory
  O(v) for the visited set and C, O(ef) for W.
- **Tests that catch mistakes**: five deliberate bugs (a stop rule using `>=`, ties ignored, W
  never dropping its worst, the wrong sign on the node, no trim to ef) each make tests fail.
- *Not chosen:*
  - greedy search on every layer: it stops at local minima. HNSW uses ef = 1 only above layer 0,
    where it only needs a good starting point;
  - a sorted list for W (`bisect.insort`): O(ef) per insert against O(log ef);
  - one heap for C and W: a binary heap gives cheap access to its smallest or its largest item,
    not both;
  - a NumPy boolean visited array of size N: clearing it costs O(N) per search (1 MB at 1M nodes),
    a set costs O(v). hnswlib reuses an array of per-search tags so nothing is cleared; a
    candidate for step 19.

## HNSW insertion and neighbour selection (step 17)

`vectorforge/indexes/hnsw.py`: `HNSWIndex(dim, metric="l2", m=16, ef_construction=100,
ef_search=50, *, selection="heuristic", seed=0)`, with the rules `select_heuristic` and
`select_simple`. `LayeredGraph` gained `nodes_on`, `degrees` and `reachable` (a breadth-first
search, BFS). Measured in E6.

- **Insertion (the paper's Algorithm 1).** A new vector gets a random level. A greedy walk
  (ef = 1) through the layers above it finds a start. On each of its own layers, a search with
  ef_construction finds candidates, up to M become its links, and all candidates start the search
  one layer down.
- **Links go both ways.** A new node can only choose older nodes; without a link back, no walk
  could go from an old node to a newer one.
- **A list that overflows is cut back** (limit 2M on layer 0, M above) with the same selection
  rule, seen from the node that owns the list. The new link may be the one dropped.
- **The heuristic (Algorithm 4), the default:** going nearest first, keep candidate e only if
  d(e, r) >= d(e, q) for every neighbour r already kept. Otherwise r already covers that
  direction. Example, q = (0, 0), M = 2: from a (2, 0), b (2, 1), c (3, 0), w (-3, 1) it keeps a and
  w, one link each way; the 2 nearest are a and b, both east.
- **Search (Algorithm 5)**: greedy down to layer 1, then layer 0 with ef = max(ef_search, k).
  `ef_search` can be changed without rebuilding, like IVF's nprobe.

**Why the heuristic is the default (E6, one seed):** on clustered 10K it reaches recall@10 0.943 at
ef_search 10 against 0.781, and 1.000 at 40 against 0.878. It is not better everywhere: on random
data simple is ahead up to ef_search 40, and only partly because its lists are longer.

**The heuristic does not guarantee connectivity.** It makes links between clusters more likely; it
does not make every node reachable. Three things can go wrong, all measured on 10K vectors (E6):

1. **The other cluster may not be among the ef_construction candidates.** The rule can only keep
   what the search offers. With 10 clusters of ~1,000 vectors, all 100 candidates came from the
   node's own cluster in 5,000 of the last 5,000 insertions, and only 0.6% of layer-0 links lead to
   another cluster. With 100 clusters of ~100 vectors it was 7.9% of insertions and 29% of links.
2. **The list may fill up first.** Selection stops at M links, before the farther candidates are
   looked at: 6% of insertions with 100 clusters, 30% with 10 clusters, 42% on random data.
3. **Shrinking leaves one-way links.** A node keeps its own links, but every node it links to may
   later drop the link back. Then nothing points to it and no walk can arrive.

Nodes BFS misses with the heuristic, from the entry point (seed 0, M = 16, ef_construction = 100):

| Data | Layer 0 | Layer 1 |
|---|---:|---:|
| clustered 1K, 100 clusters | 0 of 1,000 | 0 of 60 |
| clustered 10K, 100 clusters | 0 of 10,000 | 0 of 619 |
| clustered 10K, 10 clusters | **20** of 10,000 | 0 of 619 |
| random 10K | **43** of 10,000 | **9** of 619 |

All 63 missed on layer 0 have no incoming link at all (reason 3). The heuristic had left them few
links of their own (1.4 and 2.6 on average), so few nodes ever linked back. **No ef_search finds
them, not even a search for their own exact vector.** On random data none of the 43 was a true
top-10 neighbour of any of the 1,000 queries, so recall@10 does not show the problem. Simple
selection misses nodes too: 39, 14 and 102 on layer 0 of the three 10K datasets.

**Not fixed in this step.** Possible repairs: refuse to drop a node's last incoming link, or link
unreachable nodes again after a build. Step 21 repairs lists after deletes, but does not look for
unreachable nodes either.
`graph.reachable(0)` finds the affected nodes today. The reachability test passes on its data,
which was fixed before the first run; it is a regression check, not a proof.

- *Not chosen:*
  - keepPrunedConnections (refill lists up to M with rejected candidates): less varied links.
    Untested here; it might also reduce the missed nodes, by giving them more links back;
  - extendCandidates (also offer the candidates' neighbours): the paper suggests it for extremely
    clustered data, which is reason 1; it costs many more distances;
  - one entry point per layer while inserting (hnswlib): we pass all candidates down, as the paper
    does;
  - an exact nearest-neighbour graph: O(N^2) to build, and its links stay inside clusters.

## Choosing HNSW's parameters (step 18)

Measured in E7 (`benchmarks/bench_hnsw.py`). The defaults stay M = 16, ef_construction = 100,
ef_search = 50: recall@10 0.957 in 1.13 ms on clustered 100K, 2.5x faster than brute force.

The three settings are fixed at different times, so choose them in this order:

1. **M, by memory** (fixed at build; changing it means a rebuild). More links per node give the walk
   more ways to go. The graph costs 85 / 149 / 276 bytes per vector for M = 8 / 16 / 32; build time
   hardly changes. Avoid M = 8: 0.830 recall@10 at ef_search 50 against 0.957, and 858 of 100,000
   nodes unreachable against 178.
2. **ef_construction, by build time** (fixed at build). It costs time only, not memory: 50 → 200 takes
   2.4-3.5x longer. Keep it at 100 or more: at 100K, a graph built with 50 stops at recall 0.985 at
   ef_search 400, and a search setting cannot repair it. The reason is not known (E7, Result 5).
3. **ef_search, by the recall you need** (free to change, even per query). On clustered 100K: 50 for
   0.95, 100 for 0.99. How large it must be depends on the cluster size more than on N: at ef_search
   10, recall was 0.943 on 10K vectors in clusters of ~100, but 0.697 on 10K in clusters of ~1,000,
   close to the 0.658 on 100K in clusters of ~1,000. So raise it when clusters get larger; more
   clusters of the same size matter much less.

- **What a huge ef_search guarantees:** with ef_search = N the search is exact *among the vectors it
  can reach*, not among all of them. Tested on graphs with unreachable nodes
  (`test_ef_search_of_n_is_exact_among_the_reachable_vectors`) and checked on all 18 graphs of E7:
  each neighbour still missing was unreachable.
- **The times in this section are those of the Python version.** Step 19 makes HNSW about 14x faster
  at 100K. Recall is unchanged, so the advice on the three settings still holds; which index to use
  when, and M = 16 against 32, are decided there.
- *Not chosen:*
  - a full grid of M x ef_construction: 9 builds per dataset instead of 5, for combinations that
    matter less than each setting alone;
  - setting ef_search automatically from a target recall: it needs ground truth for sample queries.
    Possible later with the evaluation harness.

## Making HNSW fast (step 19)

`vectorforge/indexes/hnsw_fast.py` holds HNSW's inner loops compiled to machine code with Numba.
`HNSWIndex(..., compiled=None)` uses them when Numba is installed, `True` requires them, `False` runs
the Python version. Measured in E8 (`benchmarks/bench_hnsw_fast.py`).

**Before and after** (clustered data, 128-D, M = 16, ef_construction = 100, ef_search = 50, one
thread; same recall in both versions):

| N | recall@10 | build, Python | compiled | | QPS, Python | compiled | | batched QPS, Python | compiled | |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1.000 | 1.52 s | 0.035 s | 43x | 1,203 | 36,201 | 30x | 1,219 | 67,450 | 55x |
| 10K | 1.000 | 19.1 s | 0.47 s | 41x | 1,230 | 36,116 | 29x | 1,248 | 69,443 | 56x |
| 100K | 0.957 | 206 s | 8.1 s | 25x | 929 | 13,235 | 14x | 942 | 16,256 | 17x |

- **Profile first.** On clustered 10K a query scored 316 vectors in 54 NumPy calls, about six at a
  time, and only ~6% of its time was spent multiplying. A distance call costs about 12 µs to start and
  0.05 µs per vector. So the time went into starting calls, not into arithmetic.
- **Why not vectorise more?** The neighbours of one node were already scored in one call. Larger
  batches are impossible: the walk must see these distances before it knows which node comes next. The
  fixed cost itself had to go, and that means compiled loops.
- **Numba is used only as a compiler.** It translates our own Python functions into machine code at
  their first call (just-in-time, JIT) and keeps the result on disk. It contains no index and no
  search. It is optional: `pip install "vectorforge[fast]"`. Without it the same algorithm runs in
  Python. The first call after installing waited 9 s for the compiler; later runs load the result in
  about 0.1 s.
- **The Python version stays, as the reference.** It is easier to read and explain, and the tests run
  against both. `tests/test_hnsw_fast.py` also compares the two graphs list by list.

**What changed inside, and what did not.** The compiled code makes the same comparisons on (distance,
node), in the same insertion order:

- **One sorted array instead of two heaps.** It holds the best ef nodes, nearest first, each marked
  expanded or not. Each turn expands the nearest unexpanded node; the walk ends when there is none.
  These are the heaps' choices: a node pushed off the end is farther than the worst result, and
  `search_layer` stops when it meets such a node. Placing a node costs O(ef) instead of O(log ef), but
  sliding a few numbers along is so cheap that it is faster at every ef tested (10 to 400).
- **Visited marks instead of a set.** `marks[node]` holds the number of the last walk that saw the
  node, so a new walk only takes the next number and clears nothing: O(1) to start, 4 bytes per node.
  Two walks must never share one set of marks at the same time, so every thread borrows its own (step 23).
- **SIMD distances.** SIMD instructions add several products at once, which changes the order of the
  sum. Float addition depends on the order in its last digit, so the compiler does this only with
  permission (fastmath `reassoc`): 18 ns per distance instead of 90-116 ns. The flags that assume there
  is never an inf or a NaN stay off.
- **Lazy distances in the heuristic.** The Python version computes all C x C distances between the
  candidates in one call. The compiled one computes a distance when the rule asks for it and stops at
  the first link that is too close.

**Is it the same graph?** Yes, except where two candidates are almost equally far and the last digit
decides. On clustered data no list holds other links at 1K or 10K, and 26 of 106,663 do at 100K; 1 of
6,000 searches there returned other ids. Given the same version, data, order and seed, a build is still
repeatable. Python and compiled builds are not promised to be bit-identical.

**A compiler bug to know about.** With Numba 0.68 on Python 3.14, a list comprehension inside
`_link_back` made the compiled function lose its writes to the graph, without an error: every link back
was missing. Ten existing tests failed, which is how it was found. The smallest failing case writes to
an array unpacked from another compiled function's tuple and has a comprehension in the same function.
Numba's clean-up of code it believes unused is the likely cause, not a proven one. So `hnsw_fast.py` uses
plain loops only, and a test refuses comprehensions in that file.

**Which index when** (synthetic data, one thread):

- up to ~10K vectors: brute force. It is exact, needs no build and takes under 0.2 ms. HNSW is 4-9x
  faster on clustered data if that matters;
- 100K, clustered: HNSW. 0.076 ms at recall 0.957 and 0.111 ms at 0.992, against IVF's 0.24 ms and brute
  force's 2.7 ms. Take IVF for recall close to 1.000, where the two are about equal, or when build time
  or memory counts: IVF 256/4 builds in 2.5 s instead of 8.1 s and takes 65.8 MB instead of 79.3 MB;
- 100K without structure: brute force for batches or for recall of 0.95 and above. For single queries at
  recall 0.94, HNSW with M = 32 and ef_search 400 is 2.1x faster.

**M stays 16.** M = 32 still gives more recall in the same time on clustered 100K (0.989 against 0.967 in
0.086 ms), because raising ef_search instead expands many more nodes whose neighbours are mostly known
already (E8, Result 4). But M = 16 has the fastest setting for recall 0.95 and 0.99 at every clustered
size, with 14% less memory, and this is one seed of synthetic data. Step 30 repeats the comparison on
real embeddings.

- *Not chosen:*
  - only trimming the Python code: the start of each NumPy call would remain;
  - C++ or Cython: as fast, but a build step for everyone who installs the project, and a second
    language to explain;
  - hnswlib or another library: forbidden, and the point is to write it ourselves;
  - Numba's `parallel=True`: threads are step 23, and mixing them in here would hide what compiling
    alone brings.

## Saving and loading (step 20)

`index.save(folder)` and `Index.load(folder, mmap=False)` for all three indexes, `VectorForge.save` and
`VectorForge.load` for any type. `vectorforge/persistence.py` holds the folder format; measured in E9
(`benchmarks/bench_persistence.py`).

**The format.** One folder per index: `header.json` (format name, version, index type, dim, metric,
count, build and search settings, names of the arrays) and one `.npy` file per array, which is a short
header followed by the array's bytes as they are in memory.

- **No pickle.** Unpickling a file can run any code hidden in it. Arrays are written and read with
  `allow_pickle=False`; a test puts a harmful pickle in the folder and checks that it is refused and
  never runs.
- **A version number**, checked before anything else. Another version is refused with a clear message, and
  not overwritten either: a folder from a newer VectorForge survives a save by an older one.
- **Saved exactly, so results are identical.** Vectors are not normalised again for cosine: that would
  change last digits. The squared norms are saved although they could be computed, because computing them
  reads every vector, which mapping is meant to avoid.
- **Not saved, because the rest gives it back:** the id -> row dict, IVF's sorted lists (from each row's
  cell), HNSW's positions of the upper lists (from the levels).
- **HNSW's random generator is saved too.** Otherwise "load, then add" would draw other levels than "add
  without saving", and build another graph. A test compares the two byte for byte. `compiled` is not
  saved: it belongs to the machine, and `HNSWIndex.load(..., compiled=...)` can choose it.

**Replacing a saved index takes two renames**, because a folder cannot be renamed onto one with files in
it. For an index at `idx`:

| step | a crash after it leaves | loading then gives |
|---|---|---|
| 1. write `.idx.vectorforge-new`, header last, and wait until the disk confirms it (fsync) | `idx` untouched | the old index |
| 2. rename `idx` to `.idx.vectorforge-old` | no `idx` | the old index from there, with a warning that says where it is |
| 3. rename `.idx.vectorforge-new` to `idx` | both copies | the new index |
| 4. delete `.idx.vectorforge-old`, header first | the new index and leftovers | the new index |

- After a crash between 2 and 3 the old index is used, although the new one is complete: that `save` never
  returned, so nobody was told that it had worked. Loading never changes the disk; the next save renames
  the old copy back before it starts, and clears leftovers.
- If a step fails without a crash (a full disk, Ctrl-C), save undoes what it did and raises.
- The test does not choose the crash points by hand. It kills the program before the 1st, 2nd, 3rd, ...
  file operation of a save until one save survives, also starting from an already interrupted save. At
  every point one whole index loads, old or new, and the next save works.
- **A save only replaces an index.** It refuses a file, a folder without our header, and an index folder with
  any extra file in it, because replacing would delete those. It never deletes a whole tree.
- Costs: twice the disk space during a save, and the wait for the disk.

**Memory-mapping** (`mmap=True`). The arrays look the same, but the system reads each page (4 KB) from the
disk when it is first touched. It moves the reading from the load to the first searches; it does not
remove it. Measured at 100K, in ms (E9; building HNSW again takes 9,033 ms, IVF 3,859 ms):

| | files not in memory (cold): load + 1 query | load + 100 | files still in memory (warm): load + 1 query | load + 100 |
|---|---:|---:|---:|---:|
| brute force, into memory | 44 | 321 | 18 | 297 |
| brute force, mapped | 39 | 315 | 9 | 279 |
| IVF, into memory | 47 | 84 | 23 | 60 |
| IVF, mapped | 59 | 102 | 13 | 51 |
| HNSW, into memory | 62 | 70 | 30 | 37 |
| HNSW, mapped | 80 | 121 | 16 | 24 |

- **The default is reading into memory.** From a cold disk, HNSW and IVF jump from page to page and wait each
  time, so mapping loses from the first query on.
- Map an index whose files are still in memory (it saves one copy of the vectors), that several programs
  should share, or that is larger than memory. The last is what mapping is known for, but we did not
  measure it.
- **Copy-on-write mode:** the arrays can be changed, but the changes stay in this program's memory and never
  reach the file. Read-only arrays would be another type for Numba, whose compiled insertion would not
  accept them.
- **The first `add` copies all the vectors into memory.** A saved index has no spare room, so the store is
  full after every load, and growing it means new arrays, twice as big. A mapped index then needs as much
  memory as any other. Without mmap the first add costs a copy too, but no lasting extra memory for the
  vectors. An index that is meant to stay mapped should only be searched.
- HNSW's graph (~141 B per vector) is read during the load even when mapped, for the checks below.

**Checked at load, because compiled code does not check.** Numba follows a link without looking whether that
node exists, so one damaged number could crash the program or give wrong results in silence. A load checks
the type and shape of every array, that ids are unique and not negative, IVF's cells, and in the graph:
levels, list lengths, links, that an upper link leads to a node living on that layer, and the entry
point. Everything wrong ends in one error type, `IndexFileError`, that says what and where. Beyond the
tests, random bytes were changed in saved HNSW folders and the result loaded and searched, about 130,000
times: no crash. It did show that NumPy can raise nearly any exception for a damaged `.npy` header, which
is now caught.

**What this does not protect against:**

- Damage that still looks valid: a changed vector, or a link to another existing node, gives slightly
  wrong results without an error. Only checksums would find it, and checking them reads every byte.
- Two programs saving to one path at once, or one loading while another saves.
- Tested on Linux only.

- *Not chosen:*
  - `pickle`: see above; it also breaks when a class changes;
  - one `.npz` file: NumPy cannot map arrays inside it;
  - HDF5 or SQLite blobs: a dependency, or a copy per read, for what `.npy` files already do;
  - overwriting the files in place: a crash leaves half an index, and programs that map them would see the
    change or crash;
  - Linux's exchange of two folders in one step (`renameat2`): no moment without `idx`, but only on Linux
    and not available from Python directly;
  - data in numbered sub-folders and a small file naming the current one: a single rename, but an index
    would no longer be a plain folder that can be read and copied by hand.

## Deleting and compacting (step 21)

`index.delete(ids)` and `index.compact()` for all three indexes, `VectorForge.delete` and
`VectorForge.compact`. Measured in E10 (`benchmarks/bench_delete.py`).

> **A deleted vector is not erased at once.** `delete` hides it from every search, but its numbers stay in
> memory, and in every file saved afterwards, until `compact()`. That runs by itself only when more than 20%
> of the rows are dead. To erase data for certain (a user asks for it, say): `delete`, `compact`, `save`.
> Copies saved earlier are other files and keep it. A test checks both halves of this.

**Tombstones.** All vectors are rows of one matrix, and IVF's lists and HNSW's graph are made of row numbers.
Closing the gap after every delete would move up to N rows and change those numbers. So a row stays, and
only its mark changes: **-1 means dead** in every array, as an id (which is already "no result"), as an
IVF cell and as an HNSW level.

- An unknown id raises an error and nothing is deleted, as with `add`. A deleted id can be used again; the
  new vector gets a new row. There is no `update`: delete, then insert.
- **Brute force** still scores dead rows, since skipping them would break up the one matrix multiply, and
  sets their distance to +inf. If too few live rows are left, a dead row's id and distance are exactly the
  usual padding.
- **IVF** takes dead rows out of its lists, so searches never touch them. Cells keep their centroids, but a
  search ranks **empty cells last**. Otherwise a query near a deleted group spends its nprobe on cells without
  vectors: with 40 of 100 clusters deleted, recall was 0.836 and some queries got fewer than 10 results. Now
  it is 0.971 (a rebuild: 0.953). *Not chosen:* removing empty centroids, because the cell may fill up again.
- **HNSW** takes dead nodes out of the graph and repairs it.

**HNSW repair.** Nodes are also the roads: in A -> B -> C, deleting B leaves C out of reach. For every list
that loses a link:

1. keep its live links, and fill the free places from the lists of the nodes it lost, nearest first, by the
   same heuristic rule as in a build;
2. every node in the repaired list links back if it has a free place, as after an insertion;
3. if the entry point died, the live node on the highest layer takes over (the lowest id on a tie).

How the rule was chosen, on clustered 100K (recall@10, seed 0, from a test before the code was written):

| after deleting at random | 10% | 40% |
|---|---:|---:|
| only drop the links to dead nodes | 0.949 | 0.855 |
| choose every affected list again from scratch | 0.943 | 0.958 |
| keep the live links and fill the gaps | 0.959 | 0.968 |

Choosing the whole list again is worse because the heuristic also drops good links that had been added as
links back. Step 2 was then tested on four seeds before it became the default, and again in E10: it was
better in all 16 comparisons, by 0.5 to 3.4 points of recall.

Against a rebuild (E10, 100K): equal within a point after random deletes of up to 40%. After deleting whole
clusters HNSW is weak for queries whose own cluster is gone (recall 0.44), and a rebuild hardly helps (0.51):
their neighbours are spread over several far clusters. A larger `ef_search` does help.

- **Why not keep dead nodes as roads and filter them from the results?** With random deletes that works. But
  a query near a deleted group finds almost only dead nodes, and its ef_search places are used up.
- **Cost.** Links are one-way, so finding who points to a dead node means reading every list: O(N x M) per
  call, for one id or for thousands. Delete in batches: at 100K one id takes 9 ms and 10,000 take 0.68 s,
  which is 0.07 ms each. *Not chosen:* storing the incoming links too, which makes every insertion and the
  memory pay for deletes.
- Repair does not look for nodes that no link leads to. Plain insertion leaves some too (E6). Deleting did not
  add any in E10: 178 of 100,000 before, 148 after deleting 10% at random, 91 after 40%.

**Compaction** copies the live rows together and renumbers IVF's cells and HNSW's links. Nothing is searched or
trained again, and results stay the same. `delete` does it by itself above 20% dead rows: copying the 80% that
is left, after at least 20% was deleted, is at most 4 row copies per delete, O(D) amortised. Both copies
exist for a moment. HNSW at 100K takes about 25 ms, against 9 s for a build. Queries get faster only for brute
force (E10: 40% less time with 40% deleted), since the other two never visit dead rows. *Not chosen:* reusing dead
rows for new vectors, which saves the copying, but an HNSW node's level and lists belong to its row, and rows
would no longer be in insertion order.

**Saved files** can hold tombstones, so the format is now **version 2**: `count` is the number of live vectors
and the new `rows` the number of rows. Version 1 files still load, because everything in them means the same.
Version 1 code refuses version 2 files instead of showing deleted vectors. Loading also checks that ids, cells
and levels agree on which rows are dead and that no link leads to a dead node.

## Metadata filtering (step 22)

`VectorForge.insert(ids, vectors, metadata=[...])` and `search(query, k, where={"category": "cs.CL", "year":
{"gte": 2020}})`. Measured in E11 (`benchmarks/bench_filter.py`).

**Three steps, kept apart.** SQLite says which ids fit (`MetadataStore.ids_where`), the index turns them into a
`RowFilter` (`Index.allow`), and any number of searches use it (`allowed=`). SQLite never sees a vector, and the
indexes never see metadata: they would take a list of ids from anywhere.

**The table** has one row per vector and key, `(key, type, value, id)`, sorted in that order. The ids for one
condition lie next to each other, so finding them costs O(log + the ids that fit). *Not chosen:* a JSON text per
vector, which must be parsed for all N whatever the filter; one column per key, because a column name cannot be
a parameter; an index per category, since filters combine freely.

**What equals what** (`tests/test_metadata.py` checks every line):

| stored | condition | fits | why |
|---|---|---|---|
| 2023 | `"2023"` | no | a number is not a text |
| 2023 | `2023.0`, `{"gte": 2022.5}` | yes | all numbers are compared as numbers |
| `"abc"` | `{"gte": 2020}` | no | SQLite sorts every text after every number and would say yes |
| `True` | `1` | no | SQLite has no True and stores 1, so the type is stored next to the value |
| `True` | `{"gt": False}` | error | True and False have no order |
| no such key | anything | no | a missing key fits nothing; `None` is refused, so there is one way to say "unknown" |

There is no "not equal": whether a vector without the key should fit has no good answer. There is no OR between
keys either; `{"in": [...]}` covers several values of one key.

**SQL injection.** Keys and values are always parameters (`?`), comparisons come from a fixed list, and nothing
else of the filter gets into the SQL.

**All or nothing.** `insert` puts the metadata into a SQLite transaction first. Then the index makes all its
checks before it writes a vector. If either refuses, the transaction is undone, so no id ever has one without
the other. `delete` works the same way. *Not covered, as before:* Ctrl-C or a full memory in the middle of
HNSW's insertion.

**Saving.** The database is saved as one more array, `metadata.npy`, in the index's folder. So the renames of
step 20 protect both together: a test kills the program at every step of a save, and vectors and metadata were
always from the same one. The format is **version 3**, because older code would drop the metadata at its next
save. Versions 1 and 2 still load. A loaded database must have exactly our tables (a trigger would be SQL that
runs later), pass SQLite's own check, and only name ids that are in the index.

> Deleted metadata is overwritten at once (`secure_delete`), unlike a deleted vector's numbers, which stay until
> `compact()`.

**A `RowFilter`** holds the rows that pass as a mask (N bytes) and as a list. Row numbers mean something else
after an insert, a delete or a compaction, so it also holds the store's `state`, an object replaced by every
change. An old filter is then an error instead of a wrong answer. The engine keeps the last 8 filters, because
making one can take longer than searching with it.

**How each index filters**

- **Brute force** copies the rows that pass into a small matrix, or scores everything and sets the others to
  +inf. Copying a row costs about as much as scoring it 3 times, so for one query it pays below 25%.
- **IVF** makes inverted lists of the rows that pass, and opens cells until it has scanned as many rows as
  without a filter. nprobe cells alone would hold too few, the lesson of the empty cells in step 21. When no
  more rows than that pass, it scans all of them and is exact.
- **HNSW** filters inside the walk on layer 0: a node that does not pass is still a road, but no result. The walk
  ends when it has ef results that pass and nothing nearer is left. *Not chosen:* leaving such nodes out of the
  walk, which cuts the graph into pieces; filtering afterwards, which can leave nothing (E11 compares it).
- **HNSW switches to brute force** when few pass. A walk has to meet about ef x N / m nodes to find ef that pass,
  if m of N do. Brute force scores m. So they take equal time where m^2 = c x ef x N. The formula predicted
  c = 20. Measured, it is 5.3-5.5 at 10K and 5.8-6.4 at 100K, so the code uses **c = 6**: brute force below
  17% of 10K vectors and below 5.5% of 100K. Without the switch, a filter that 0.1% of 100K pass takes 22 ms
  instead of 0.03 ms.
- **Always k results** if k vectors pass: a walk that ends with fewer, because the graph has unreachable nodes
  (E6), is finished by brute force.

**What E11 found** (100K). With filters that have nothing to do with where a vector is, HNSW's recall is never
lower than without a filter (0.95), and no point is slower than about 0.4 ms. *Known weakness:* a filter that
leaves out the region the query is in. With 10 of 100 clusters passing, the walk finds 75% of the neighbours of
such queries in 1.6 ms, and brute force all of them in 0.9 ms. The switch counts how many pass, not where they
are. IVF finds 98% in 0.3 ms, and a larger `ef_search` helps HNSW. A filter used once costs more to make than
its search, from 4 times as much (1% pass) to 200 times (all pass). With a kept filter, a search through the
engine takes 0.04-0.28 ms, 0.01 ms more than the index alone.

## Several threads (step 23)

`search_batch(queries, k, n_threads=4)` and `IVFIndex.build(ids, vectors, n_threads=4)`. The default is 1.
Measured in E12 (`benchmarks/bench_threads.py`).

**How many threads: at most as many as there are fast cores, 4 on this laptop.** 100K vectors, a batch of 1,000 queries, against 1 thread:

| index | 2 threads | 4 threads | 8 threads (4 fast and 4 slow cores) |
|---|---:|---:|---:|
| brute force | 1.83x | 2.94x | 3.38x |
| IVF | 1.85x | 2.70x | **0.41x** |
| HNSW | 1.89x | 3.46x | 3.75x |

With 8 threads IVF is slower than with one. The same 8 threads on the 4 fast cores alone are 4.7 times faster (rough test), so it is the slow
cores that hurt: probably one of them holds the GIL while the fast ones wait. Something similar happens to every index when many threads ask
single queries: with 8 threads all of them together answer fewer than with 4, and one query takes 6 to 21 times as long. IVF-PQ was not measured, but has the same
kind of Python loop as IVF. *Not chosen:* a limit in the code. The right number depends on the processor, and the caller knows it.

**Why threads work here at all.** The GIL (global interpreter lock) lets only one thread run Python code at a
time. NumPy gives it back during large operations, and our compiled search does too (`nogil=True` on
`search_rows`). The compiled insert of HNSW (`insert_node`) gives it back since step 29, for searches that run next to a build. Python code
between those calls still takes turns.

- *Not chosen: processes.* Each has its own GIL, but also its own memory: the index would have to be copied or
  shared, and queries and results sent back and forth.
- *Not chosen: Numba's `parallel=True`.* It would help only HNSW. One small helper (`run_chunks`, a
  `ThreadPoolExecutor`) serves all three indexes and k-means.

**Splitting the work.** A batch is cut into chunks of 32 queries, and an idle thread takes the next chunk. So a slow
core simply does fewer of them. Every chunk writes to its own rows of the result, so no lock is needed. 32 was chosen
in a trial with brute force at 100K (8 / 32 / 128 queries: 1.10 / 0.78 / 1.35 ms per query on one thread). In the benchmark
32 and 128 are equally fast (0.76 and 0.78 ms), and all 1,000 queries in one chunk take 4.8 ms per query. Small chunks also
share the work better. For the k-means assignment it is 2,048 rows.

**The same results, bit for bit, for every number of threads.** Float arithmetic rounds, so the order of the
operations matters.

- *Chunks never depend on `n_threads`.* A matrix multiply of another shape uses other machine code at its edges and
  can round the last digit differently. Neighbours were the same with every chunk size tried, distances not.
- *k-means adds in a fixed order.* Threads only find each vector's nearest centroid and write it to that vector's
  place. No thread adds anything up. The inertia and the new centroids are summed afterwards by one thread, always
  in the same order. A test lets the last chunks finish first and gets the same bits.

**What may run at the same time**

| | with searches, `metadata(id)` and `save` | with a change |
|---|---|---|
| search, `metadata(id)`, `save` | yes, from any number of threads | **no** |
| insert, delete, compact, build | **no** | **no** |

Only one thread at a time may save. And nothing may use a collection before `load` has returned it. A search during a change could see half of it, for
example a new vector whose links are not written yet. The library does not check this rule. The REST API (step 29) enforces it with
a lock, because there strangers search and insert at the same time.

**Three things that searches did share** (every one has a test that fails without the fix):

- *HNSW's visited marks.* Walk 7 marks node A, walk 8 marks it too, and walk 7 takes A for new when it gets there by
  another link. Each running walk now borrows its own marks (4 bytes per node, 0.4 MB at 100K) and gives them back.
- *The SQLite connection.* Python's `sqlite3` keeps one prepared statement per SQL text. Two threads that ask
  `rank < 20` and `rank < 200` share it, and one can put its number in before the other's query has run. With 8
  threads about 3 of 1,000 filtered searches returned **wrong neighbours without any error**, before this step. Now
  they take turns.
- *The engine's kept filters.* Two threads that tidied up the dict at once got "dictionary changed size during
  iteration". A lock is now held while the dict is looked at or changed, but not while a new filter is made.

**Amdahl's law.** If a job takes R seconds that cannot be split and S that can, n threads need R + S/n. That
assumes that every core is as fast as the first. This processor has 4 fast and 8 slow cores, so the law promises too
much for 8 threads. The benchmark therefore also divides by what 8 threads really gain in a loop that uses nothing
but the cores (5.5x). Building IVF at 100K takes 3.50 s with 1 thread and 2.81 s with 4, where the law says 2.67: only 1.25 times
faster, because 61% of the time goes into choosing the first centroids, which is not split.

**OpenBLAS has threads of its own** for large matrix multiplies. Together with ours there are more threads than
cores. So set `OPENBLAS_NUM_THREADS=1` before Python starts when using `n_threads` > 1. For brute force 4 of our threads answer 3,893
queries per second, 4 of OpenBLAS's 1,684, and both together 2,229.

## LSHIndex: random hyperplanes (step 24)

`vectorforge/indexes/lsh.py`: `LSHIndex(dim, metric, n_tables=16, n_bits=12, n_probes=3)`, or `index="lsh"` in the
engine. Measured in E13 (`benchmarks/bench_lsh.py`).

**The idea.** A random plane through the origin gives every vector one bit: on which side it lies, `dot(r, x) >= 0`.
It separates two vectors only if it passes through the angle between them, so they get the same bit with probability
1 - angle / pi. b planes make a code of b bits, and a bucket is all vectors with the same code. A search scores the
vectors that share a bucket with the query in at least one of L tables, with exact distances.

| | formula | 8 degrees apart | 90 degrees apart |
|---|---|---:|---:|
| one bit is the same | p = 1 - angle / pi | 0.955 | 0.5 |
| all 8 bits are | p^8 | 0.69 | 0.004 |
| in at least 1 of 4 tables | 1 - (1 - p^8)^4 | 0.99 | 0.016 |

More bits make the buckets smaller (faster, but more is missed), more tables find more (and cost memory).

- **Normal random numbers for the planes**, because they favour no direction. Uniform numbers from -1 to 1 favour the
  corners of the cube, and the formula would not hold.
- **Planes of length 1.** The length does not change the side, but this makes the dot product the distance from the
  plane. Multi-probe compares these distances.
- **Multi-probe** (`n_probes` > 1). A query close to a plane could just as well be on its other side. So a search also
  looks into the buckets whose code differs in one bit, starting with the bit whose plane is closest. *Not chosen:*
  also flipping two bits at once, in order of the summed squared distances. That would find more: with 8 extra buckets
  of 12 bits, one table holds 39% of the true neighbours instead of 33% (clustered, 100K; about half of the best 8 are
  then pairs). Single flips need two lines of code and no search for the best sets, so we start with those.
- **3 buckets per table by default**, because more buckets cost time but no memory. The default was 1 until E13 showed
  what that misses. *Not chosen:* 16 bits with 9 buckets, which is faster at 100K, but finds fewer than 10 results for
  many queries when only 1,000 vectors are stored.
- **The origin for l2 is the mean of the data.** l2 neighbours stay the same when all points move together, but angles
  seen from 0 do not. `build` measures the mean once. Queries and vectors added later use the same one, and it is saved
  with the planes: with another origin the same vector would get another code and never be found. If the data moves far
  away later, build again. Cosine keeps 0 as the origin, because its angles are measured from there and subtracting
  anything would change them. An l2 index that was only ever added to uses 0: if its vectors all lie far away on one
  side, searches are right but slow. For dot the code ignores the length of a vector, so recall is lower. *Not
  chosen:* adding a coordinate that makes all lengths equal; it needs the largest length in advance.
- **One sorted array for all tables.** A key is the table number in the high bits of a uint32 and the code below it (at
  most 24 bits, 256 tables). The entries of a bucket are neighbours in it, and one binary search finds the buckets
  of all tables: 8 bytes per vector per table. *Not chosen:* a Python dict of lists per table (measured: 41 to
  195 bytes per entry, so 5 to 24 times the memory), or a place for every possible code (2^20 places per table for 20
  bits, nearly all empty).
- **`add` merges into that array**, which moves memory in proportion to N x L. So add in batches. The result is the
  same, entry by entry, as building at once (tested).
- **Fewer than k results are possible**, however many vectors are stored: nothing else was in the buckets. A plain
  search pads them, like every index does. *Not chosen:* falling back to brute force, which would hide a bad setting
  behind slow searches. A filtered search does fall back, because the interface promises k results there. It
  also scores everything that passes if that is no more than the search found before filtering.
- **Duplicates.** A close neighbour is in many of the buckets but must be scored once. Sorting the rows and dropping
  repeats takes 60 us for 9,500 entries. `np.unique` took 656 us (NumPy 2.5 uses a hash table), almost half the search.
- **Saved:** the planes (another NumPy version could draw others from the same seed), the origin, and every row's keys.
  Loading sorts them again.

**What E13 measured** (100K x 128, l2, recall@10, one query at a time, 1 thread):

- The formula, averaged over every true neighbour's own angle, is at most 0.033 away from the measured recall.
- Multi-probe saves memory, not time. For a recall of 0.955 with 16 bits: 16 tables with 9 buckets each take 12.9 MB and
  0.26 ms, 74 tables with 1 bucket each take 59.8 MB and 0.24 ms.
- 16 tables of 12 bits, all with 12.9 MB: 1 bucket per table has a recall of 0.811 (0.22 ms), 3 buckets 0.980
  (0.35 ms), 9 buckets 0.999 (0.66 ms).
- On random data nothing helps: the only setting above 0.90 scans 67% of the vectors and is slower than brute force.

**Against IVF and HNSW.** The planes know nothing about the data. That means no training, simple inserts and a formula
for the recall, but a weaker index than one made from the data (E13, clustered):

| | recall@10 | ms | memory beyond the vectors | build |
|---|---:|---:|---:|---:|
| LSH, 32 tables, 16 bits, 3 buckets | 0.962 | 0.26 | 25.9 MB | 0.52 s |
| IVF, nprobe 4 | 1.000 | 0.26 | 1.7 MB | 2.42 s |
| HNSW, ef_search 50 | 0.957 | 0.09 | 15.3 MB | 9.23 s |

So LSH is for data that changes all the time and must be searchable at once, or when a predictable recall matters
more than speed. For the RAG demo HNSW and IVF are the better choices.

## int8 storage: scalar quantization (step 25)

`vectorforge/quantize.py`: `ScalarQuantizer`. Used through `VectorStore(..., storage="int8")`, `FlatIndex(...,
storage="int8")`, `HNSWIndex(..., storage="int8")` and, since step 27, `IVFIndex(..., storage="int8")`. Measured in E14
(`benchmarks/bench_int8.py`), clustered data, 100K vectors, one query at a time:

| index | recall@10, float32 / int8 | ms, float32 / int8 | MB, float32 / int8 |
|---|---:|---:|---:|
| Flat | 1.000 / 0.970 | 2.812 / 1.147 | 64.0 / 25.6 |
| HNSW, ef_search 50 | 0.957 / 0.938 | 0.117 / 0.089 | 79.3 / 40.9 |
| HNSW, ef_search 400 | 1.000 / 0.970 | 0.318 / 0.261 | 79.3 / 40.9 |

So int8 costs about 3 of 100 neighbours, and no ef_search brings them back. Use it when memory counts, and float32 for a recall above 0.97.
Batches of 32 queries are not faster with int8 (0.797 against 0.756 ms per query).

**The idea.** Every number of a stored vector is rounded to one of 256 levels and kept as one byte (uint8) instead of
four. The levels of a dimension go from its smallest to its largest value in 255 equal steps:

    code = round((x - low) / step)          x is about low + code x step, wrong by at most step / 2

Example: values from -2.0 to 3.1 give a step of 0.02. 0.537 becomes code 127, which means 0.54.

- **The query stays float32** ("asymmetric distance"). Only one of the two sides is rounded, so the error is smaller than
  with two, and it costs nothing: q . x = q . low + (q x step) . code. The scaling moves from every stored vector to
  the one query, and codes are never decoded for a dot product.
- **One range per dimension.** *Not chosen:* one range for all. It is about as good on our data (0.965 against 0.969 in a
  trial), but a dimension with small values would get only a few of the levels. *Not chosen:* 4 bits, with a recall
  of 0.61 in the same trial.
- **`build` fixes the range**, and it is saved with the codes. Adding before a build is an error, as for IVF: from a
  single first vector every range would be one point, and all later vectors would be rounded to it. Values added
  later that lie outside are cut off at the end. *Not chosen:* widening the range. Everything would have to be decoded
  and rounded again, and the errors would add up. If the data changes a lot, build again.
- **min and max** lose nothing at the ends, but a single extreme vector makes the steps large for everyone. *Not chosen:*
  cutting off the outermost 0.1% on purpose, which needs one more setting. Look at the data for outliers first.
- **The original vectors are not kept.** Keeping them for a last exact comparison would find the lost neighbours again,
  but then nothing is saved. That idea (re-ranking) comes with IVF-PQ.
- **Norms are those of the rounded vectors.** So an l2 distance is exactly the distance to what is stored, and only
  the vector is wrong, not the formula as well.
- **Cosine divides by the rounded vector's length.** Rounding leaves lengths between about 0.996 and 1.004, and without
  the division a longer vector would look more similar. Recall on clustered data: 0.968 with it, 0.946 without (trial).
  A zero vector is not scaled, because it has no direction and its rounded version would get a random one.
- **It is a setting of the store, not an index of its own.** Ids, tombstones, growth and compaction are the same for floats
  and bytes, and every index that asks the store for its vectors gets decoded ones. LSH does not offer it.

**Brute force has two ways to multiply** (`flat._code_dots`), because BLAS cannot multiply bytes:

- up to 8 queries at a time: a compiled loop over the codes. It reads a quarter of the memory and decodes nothing.
- more: decode 1,024 rows at a time, which fit into the processor's cache, and use one matrix multiply. The decoding is
  paid once for all queries. This is also the way without Numba.

**HNSW.** The graph is built from the rounded vectors, because those are what a search meets and all that a loaded index
still has when more are added. Comparing a query with stored vectors uses the weights above. Choosing links compares two
stored vectors, so there both have to be decoded, inside the loop and without storing them
(`hnsw_fast.distance_between`). Building is still not slower: 12.1 s against 14.5 with float32 on clustered data, 48.7 against 50.8 on random data. Numba makes a second version of every compiled function for codes, from the same source.
float32 indexes give the same graphs and results as before, bit for bit (checked with hashes against the old code).

## PQIndex: Product Quantization (step 26)

`vectorforge/quantize.py`: `ProductQuantizer`. `vectorforge/indexes/pq.py`: `PQIndex(dim, metric, m=16)`, or `index="pq"`
in the engine. Measured in E15 (`benchmarks/bench_pq.py`).

**The idea.** Cut a vector into m pieces, and replace each piece by the number of the nearest of 256 typical pieces
(centroids, found by our own k-means): m bytes per vector. At 128 dimensions and m = 16 that is 16 bytes instead of 512.
Sixteen lists of 256 centroids can be combined in 256^16 ways, but only 4,096 short centroids are stored.

**A search (ADC, asymmetric distance computation).** The squared distance to a vector is the sum over its pieces, and each
piece can only be one of 256. So a query first computes the 256 possible summands of every piece (a table of m x 256).
The distance to a code is then m lookups, added up. The query itself is not rounded.

| | multiplications per query, N = 100K, D = 128 | bytes read |
|---|---:|---:|
| float32 | 12.8 million | 51.2 MB |
| PQ, m = 16 | 33 thousand for the tables, then 1.6 million lookups | 1.6 MB |

- **PQ alone is a poor index on our data:** recall@10 is 0.07 at m = 16. But 38% of the true top 10 are among the best 100 and 88%
  among the best 500. As many picked at random from the query's own cluster would hold 10% and 50%. So PQ is a cheap
  first step before exact distances (re-ranking), and m = 4 or 8 do little more than find the cluster.
- **Time:** 0.028 ms per byte of code plus 0.44 ms that do not depend on m (probably mostly picking the best 10 of 100K distances). At m = 16
  one query takes 0.87 ms, against 1.14 with int8 and 2.80 with float32. With 32 queries at a time float32 is faster (0.77 against 0.85 ms).
- **256 centroids per piece**, because their numbers fill one byte exactly. *Not chosen:* 16 centroids (half a byte), which
  allow faster lookups with SIMD instructions but have larger errors.
- **The pieces are the dimensions in their given order.** PQ treats them as independent. *Not chosen:* rotating the data
  first so that this is truer (OPQ). It needs another training step, and on our synthetic data, which has no
  structure inside a cluster, it could not help.
- **10,240 training vectors by default** (40 per centroid). More gave nothing (25,600 in E15; 65,536 in a trial, which took 5 times as long). On
  our synthetic data even 256 give the same recall, in 0.7 s instead of 2.9, probably because it has no structure inside a cluster to learn. Real data
  may need more, so the default stays until it is tested on real data (step 30): `train_size`.
- **`build` learns the centroids**, and they are saved with the codes. Adding before a build is an error, for the same reason as
  with int8. With fewer than 256 vectors the codebooks are smaller: every vector is a centroid, and nothing is rounded.
  Vectors added later are rounded to those few, so build again once there are more. Asking for fewer than 256
  training vectors (`train_size`) is an error.
- **m must divide the dimension.** *Not chosen:* pieces of different lengths, which would make every loop more complicated.
- **Cosine: vectors are normalised before training and before encoding**, by the store. What the codes stand for is not exactly
  of length 1: on average shorter, because a centroid is a mean and lies further inside than its vectors (0.71 to 1.01 in
  the trials). So a search divides by the true length: recall 0.081 with the division, 0.062 without.
- **PQIndex is a FlatIndex with another store.** Both score everything, so filters, deletes, compaction, threads and files are the
  same code. Only the distance function (`flat._table_sums`) and the settings differ. *Not chosen:* PQ as a storage of
  HNSW too. Its links would be chosen by distances that cannot tell near vectors apart.
- **Two versions of the lookup loop**, compiled and NumPy. They add the pieces in the same order and give the same numbers, bit for
  bit. Many queries at a time gain nothing, because each has its own tables.
- **Codes from a file are checked** if there are fewer than 256 centroids: a code without a centroid would make the compiled loop
  read outside its table. With 256 every byte is valid.

**`storage="pq"` and `PQIndex` are not two ways to do the same.** The storage is only how the store keeps its matrix: m bytes per row,
and the codebooks to read them. It cannot search. PQIndex is the index that users create: it checks the settings (m, train_size),
trains in `build`, and scores codes with tables. The storage is internal. FlatIndex and HNSWIndex refuse it with a message that
names PQIndex, because it needs settings that they do not have. Only PQIndex uses it. IVF-PQ does not (step 27): its codes stand for
residuals, which mean nothing without their cell, and the store knows no cells.

| storage | who offers it | bytes per vector at D = 128 |
|---|---|---:|
| `"float32"` | every index | 512 |
| `"int8"` | FlatIndex, HNSWIndex, IVFIndex, and IVFPQIndex to re-rank with | 128 |
| `"pq"` | internal: PQIndex | m, 16 by default |
| `"none"` | IVFPQIndex, without re-ranking | 0 |

**Memory, 100K vectors, m = 16:** codes 1.60 MB + codebooks 0.13 MB + ids, lengths and the id -> row dict 12.84 MB = 14.57 MB,
against 64.04 MB for float32. No original vectors are kept. The ids are now 88% of the index.

**Proposal for step 27: where the vectors for re-ranking live.** Int8 in RAM by default, float32 as an option:

- *Int8 in RAM:* 128 bytes per vector. Re-ranking 500 candidates takes 0.08 ms and loses 0.008 in recall against float32 (0.869
  against 0.877). With the codes that is 144 bytes per vector instead of 512.
- *Float32 in RAM:* exact, but 528 bytes per vector with the codes, more than without PQ.
- *Disk:* `load(mmap=True)` can already do this without new code, for both. It is as fast as RAM once the system has the
  file in its cache. A query that has to read from the disk took 50 ms, so it should be a choice and not the default.

With better vectors in RAM, PQ saves no memory: int8 alone takes 128 bytes per vector and has a recall of 0.970 (E14), against
144 bytes and 0.869. What PQ can then save is time, by reading 16 bytes per vector instead of 128 in the first step. It saves
memory only when the better vectors are on disk, or left out. So step 27 has to compare IVF-PQ with re-ranking against IVF
over int8 vectors, not only against float32.

## IVFPQIndex: IVF-PQ with re-ranking (step 27)

A search has three stages: the nprobe nearest cells, as in IVF; a rough distance to every vector in them, by codes of m = 16 bytes; and
exact or int8 distances for the best `rerank` = 500 of them.

Measured in E16 (`benchmarks/bench_ivf_pq.py`): 100K vectors, 256 cells, one query at a time, 1 thread.

- **The default needs more memory than IVF with int8: 148 bytes per vector against 128,** counting only vectors and codes. The codes (16)
  and their lengths (4) come on top of the int8 vectors (128) that the re-ranking needs. The whole index: 295 bytes per vector
  against 274. PQ is known for saving memory, but here it does so only without vectors in RAM (100K vectors, 256 cells):

| | codes with their lengths, bytes per vector | vectors in RAM | **whole index in RAM** | on disk | best recall@10 on clustered data |
|---|---:|---:|---:|---:|---:|
| IVF, float32 | | 512 | 658 | 0 | 1.000 |
| IVF, int8 | | 128 | **274** | 0 | 0.970 |
| IVF-PQ, `"int8"` (default) | 20 | 128 | **295** | 0 | 0.969 |
| IVF-PQ, `"float32"` | 20 | 512 | 679 | 0 | 0.999 |
| IVF-PQ, `"int8"` on the disk | 20 | 0 | **146** | 149 | 0.969 |
| IVF-PQ, `"float32"` on the disk | 20 | 0 | **146** | 533 | 0.999 |
| IVF-PQ, `"none"` | 20 | 0 | **167** | 0 | 0.310 |

- **So 20 bytes per vector are the codes, not the index.** With the vectors on the disk the whole index keeps 14.6 MB in RAM for 100K
  vectors, 146 bytes per vector. That is 1.9 times less than IVF with int8, not 6 times. Where they go:

| part | MB | bytes per vector | where, with `mmap=True` |
|---|---:|---:|---|
| id -> row lookup (a Python dict) | 11.64 | 116.4 | RAM |
| codes | 1.60 | 16.0 | RAM |
| cell lists (the rows, sorted by cell) | 0.80 | 8.0 | RAM |
| lengths of the coded vectors | 0.40 | 4.0 | RAM |
| codebooks | 0.13 | 1.3 | RAM |
| **in RAM** | **14.58** | **145.8** | |
| int8 vectors | 12.80 | 128.0 | disk |
| ids by row | 0.80 | 8.0 | disk |
| cell of every row | 0.80 | 8.0 | disk |
| lengths of the int8 vectors | 0.40 | 4.0 | disk |
| centroids and their lengths | 0.13 | 1.3 | disk |
| **on the disk** | **14.93** | **149.3** | |

  Without `mmap` all of it is in RAM: 29.5 MB. Python's own count of what a mapped load allocates is 14.59 MB. Every search reads the
  centroids, so they are in the system's cache after the first one. The lookup is 80% of the RAM, and all indexes have it. It
  finds a vector by its id, for adding, deleting and reading one; searches and filters do not use it.
- **Any index can keep its vectors on the disk** (step 20). IVF with int8 would then need 12.4 MB of RAM (counted), less than IVF-PQ. But it has
  to read every vector that it scans, and IVF-PQ only the 500 that it re-ranks. The times were not compared.
- **At equal recall it is not faster than IVF with int8 could be.** On clustered data, recall 0.95: 0.19 ms, IVF with int8 0.18.
  On random data, recall 0.50 and 0.70: 0.43 and 0.77 ms, IVF with int8 0.96 and 1.64. But that factor of 2 comes from the layout, not from the codes: if IVF
  kept its int8 vectors in the order of the cells too, it would need about 0.41 and 0.77 ms. One scanned vector is up to 2.1 times cheaper with
  codes, but IVF-PQ has to scan more cells for the same recall. A recall of 0.90 on random data is out of its reach.
- **So when to use it?** If the vectors do not fit into RAM: with the vectors on the disk, or without them (then with a low recall). With 100K vectors that
  fit easily, IVF with int8 is simpler, smaller and as good. We expect more from PQ with millions of vectors, where a search scans more
  of them; that is not measured.
- **Codes of residuals** (vector minus centroid of its cell), not of whole vectors. On clustered data the mean squared rounding error is
  10.5 instead of 27.3, and with `rerank` = 100 the recall is 0.83 instead of 0.39. On random data it is hardly better (0.38, 0.36),
  because no centroid is near. (A trial with 300 queries.)
- **One table per query, not one per cell.** With x' = c + r' for the rounded vector, ||q - x'||^2 = ||q||^2 - 2 q.c - 2 q.r' + ||x'||^2. Only
  q.r' needs the table, and it does not depend on the cell. ||x'||^2 is stored, 4 bytes per vector. Cosine and dot use the same parts.
- **The codes are kept in the order of the cells.** So a cell is one piece of memory, and nothing has to be sorted or collected. That made a
  search 1.8 to 2.7 times faster in a trial. The price: every add and every delete puts all codes in order again, O(N m), so add in batches.
- **`rerank` must be larger than k to change the recall.** With `rerank` = k the same vectors are only put in another order. A smaller number
  counts as k, so that all distances of a result are of the same kind. `rerank` = 0 returns the distances by the codes.
- **`storage="none"` with `rerank` > 0 is an error,** in the constructor, when setting `index.rerank`, and in a search. The message says
  what to do. Quietly not re-ranking would give a recall of 0.31 to somebody who asked for 0.97. If `rerank` is not given, it is 0.
- **Vectors on the disk:** `load(path, mmap=True)`. The codes are read into memory, and the lists and the id lookup are made there; the
  other arrays stay on the disk. 100K vectors, whole index:

| vectors for re-ranking | RAM, MB | disk, MB | first query, files cold | first query, files warm | later queries |
|---|---:|---:|---:|---:|---:|
| int8 in RAM | 29.5 | 0 | 0.4 ms | 0.4 ms | 0.18 ms |
| int8 on the disk | 14.6 | 14.9 | 15 ms | 0.9 ms | 0.18 ms |
| float32 in RAM | 67.9 | 0 | 0.4 ms | 0.4 ms | 0.20 ms |
| float32 on the disk | 14.6 | 53.3 | 75 ms | 1.5 ms | 0.20 ms |

  "Warm" means that the files are in the system's cache, which is RAM as well, but RAM that the system can take back. `nbytes` counts
  mapped arrays in full, as for every index. The first `add` copies the vectors into RAM (step 20).
- **A filter that few vectors pass** is answered by brute force over the store, as in IVF. Without re-ranking the codes of all vectors that
  pass are scored, so that the distances are of the same kind as without the filter.
- **IVFIndex can store int8 now** (`storage="int8"`), which this comparison needed. Its cells are found with the exact vectors.

**Later improvement, not done now:** IVFIndex could keep its vectors in the order of the cells, as IVF-PQ keeps its codes. In E16 that made
int8 searches 1.4 to 2.3 times faster. It would change how rows, deletes and saved files work, so it is a step of its own.

Not done either: OPQ (rotating the vectors before cutting them), and more than one table lookup at a time with SIMD instructions.

## The command line and `VectorForge.build` (step 28)

`vectorforge/cli.py`: `create`, `insert`, `build`, `search`, `delete`, `info`, `bench`. New in the engine: `build`, `set_search`, `info`,
`next_id`, and settings for `create`. The README has a tour.

**A collection starts as brute force, and `build` changes its index.** IVF, IVF-PQ, PQ and int8 have to see typical vectors before the first
insert, so "create an IVF, then insert" cannot work. Brute force needs nothing. So: create, insert, search exactly, and when it gets too slow,
`build("hnsw")` puts the same vectors behind another index. Ids and metadata stay, and deleted vectors are left out.

- *Not chosen:* `build` with a file of vectors. Then the index would have to be chosen before there is any data, and trying another one would
  need the file again.
- *Not chosen:* training by itself after the first N inserts. An insert that suddenly takes seconds is hard to explain.
- **The new index is finished before it replaces the old one.** So an error changes nothing, but for a moment both are in memory.
- **Nothing is built from rounded vectors.** With int8, PQ or no stored vectors the exact ones are gone. Rounding them a second time would lose recall and
  nobody would notice, so it is an error. `build --to FOLDER` keeps the exact collection and writes a second one.
- **Settings are read from each index's `__init__`** (`index_settings`), so there is one list of names. A wrong name gets the right ones as an answer.
  `set_search` changes the four settings that need no build.

**A command forgets everything when it ends,** so the folder is its memory. `insert`, `delete` and `build` load it, change it, and save it last. The save
replaces everything at once (step 20), so a command that fails leaves the folder as it was. A test compares every byte.

- **Every change writes the whole folder,** O(ND). 100K vectors are 52 MB, so 1,000 inserts of one vector write 52 GB, one insert of 1,000 writes 52 MB.
  *Not chosen:* a log of changes that is only appended to, as databases have. It needs code that repeats the log after a crash.
- **One writer at a time.** Two inserts at once both load the old state, and the one that saves last undoes the other (a "lost update"). The CLI only
  documents this. The REST API (step 29) is one program that holds the collection, so there a lock can prevent it.
- **`search` and `info` map the files** instead of reading them.

**Starting a program takes longer than a search.** 100K vectors, whole command, a rough measurement with a browser open:

| command | brute force | IVF | HNSW |
|---|---:|---:|---:|
| `search`, one query | 0.18 s | 0.19 s | 0.44 s |
| `insert`, one vector | 0.22 s | | 0.49 s |

HNSW is the slowest here, because Numba has to be loaded and the graph checked first; its search itself takes about 0.2 ms. So an index does not pay for single
commands. It pays when one program answers many queries: `--query-file` with many of them, Python, or the REST API. `search` prints the time after a
warm-up search, as all our benchmarks do, and says so.

**Errors.** What the user did wrong is one line on stderr and exit code 1. Any other exception keeps its traceback, because it is our bug. One trap: Typer ends
a command by raising `Exit`, which is a `RuntimeError`, so our own handler caught it and reported every error twice.

- **`create` and `build --to` never replace anything,** not even a collection whose save was interrupted. Its folder is missing for the moment, and the only
  good copy is the one next to it, which a new save would delete.
- **`k` is capped at the number of vectors** in `VectorForge.search`. An index pads its answer to k, so k = 10^18 asked for more memory than exists.
- **A query with NaN or infinity is refused.** Before, all its distances were NaN and the "nearest" vectors were just the first ones.
- **Metadata is one JSON object per line** (JSONL). *Not chosen:* one JSON list. With lines, an error has a line number.

## The REST API (step 29)

`vectorforge serve --data FOLDER` starts one program that keeps all collections of a folder in memory and answers over HTTP (`vectorforge/api.py`).
A command of the CLI takes 0.44 s for an HNSW search of 0.2 ms, because it starts and loads everything again. A server does that once.

**Who may do what at the same time,** in one collection:

| | searches, info | insert, delete | build | save |
|---|---|---|---|---|
| **search, info** | yes | wait | yes | yes |
| **insert, delete** | wait | one at a time | refused | wait |

Two locks do this (`vectorforge/locks.py`), because "nobody else changes anything" and "nobody searches" are two different promises. A build needs only the first one.

- **`ReadWriteLock`: many readers at once, or one writer alone.** A plain lock would make searches wait for each other. *Who goes first matters.* If readers
  always did, searches that overlap without a gap would keep an insert out forever. If writers always did, inserts without a gap would keep the searches out. So they
  alternate: a waiting writer stops new readers, and a writer that leaves lets in all readers that wait. A search waits for at most one insert.
- **`ChangeGate`: one change at a time,** and during a build the others are refused at once.

**Building next to the old index.** `VectorForge.rebuilt` makes a second collection from the vectors and leaves the first as it is. Searches go on with the old one for all
the time that this takes, and then one assignment puts the new one in its place. A search that is running keeps the one it began with. Until then both are in memory.

*No lock in the way is not enough.* At first a search during an HNSW build took 86 to 103 ms instead of 2 to 3 (rough test, 40K vectors). The compiled insert kept the GIL, so every time
a search needed it, the search waited until Python took it away from the build, which can take 5 ms, and one request needs it many times. With `nogil=True` on `insert_node` it is free
nearly all the time, and a search takes as long as usual. The graph is the same, bit for bit. The price: with one client searching without a pause, the build took about 1.5 times as long,
because some 2,700 searches ran next to it instead of some 50.

**No thread may wait too long, or too many wait.** FastAPI runs our functions in 40 threads, and a request that waits keeps its thread. Fifty inserts that wait for a
build of 15 seconds would take all 40, and then no search could start, although no lock forbids it. Two rules prevent this:

1. During a build every change gets the answer 503, "try again later", at once. Inserts that were already waiting when the build began are refused too.
2. At most 16 changes may run or wait, in all collections together. The 17th gets 503 as well. So a slow insert cannot fill the threads either.

More than 24 searches that wait for one insert can still fill the rest for a moment. They wait for that one insert and no longer.

**The order of the locks,** always from left to right:

    search          read side of the lock -> search place
    insert, delete  change place -> gate -> write side of the lock
    build, save     change place -> gate

A deadlock is a circle: A waits for B, and B for A. There is none here. Whoever has a search place has all it needs, so it ends and gives the place back. So
every reader ends, the writer gets in and ends, and the next change passes the gate. Nobody goes back to something further left.

*Why the search place comes last:* there are only a few of them for the whole server. Taken before the lock, four searches that wait for an insert into one collection would
hold all four, and searches in all other collections would stop too. A test does exactly this.

**Search places.** A semaphore (a counter of free places) limits how many searches run at the same time. E12 showed that more threads than fast
cores make every search much slower, so the default is 4. That is not final: through HTTP the server's own Python code competes for the GIL as well, and in rough trials 2 places were
better for HNSW. E17 will decide it.

**Saving** is a request of its own. Every save writes all vectors (O(ND)), so saving after each insert would make inserts slow. The price: what was not saved is lost
when the server stops, and it then names those collections. *Not chosen:* a log of every change, which a database would keep.

**What a request may look like** is checked by Pydantic before our code runs. Three settings matter:

- *strict:* `"k": "5"` and `"k": true` are errors. Python would take `true` for 1.
- *extra fields are forbidden.* With a typo like `were` for `where`, a search would otherwise ignore the filter, and nobody would notice.
- *stop at the first bad number.* A batch full of NaN would otherwise make 128,000 error messages.

**Never a 500 for bad input.** JSON has no NaN and no infinity, but Python reads and writes them all the same. Three cases needed care. FastAPI's own error message repeats the input,
so a NaN in it would break the answer. 1e300 is a normal number in JSON and becomes infinity as float32. And two vectors with numbers around 1e30 have an infinite distance, which the
answer could not hold. All of them are a 4xx with one sentence now. A `ValueError` from anywhere but the engine stays a 500, because then the bug is ours.

**At most 1,000 vectors per insert.** While the server reads the JSON of a request, no other Python code of it runs.

**Warm-up.** Numba compiles a function once more for every new kind of array. The server uses every compiled loop once before it listens: 0.3 s, and about 15 s after a fresh install.
A test builds every index with every storage and metric afterwards, and fails if anything new is compiled. It found two gaps in the first version.

*Not chosen:*

- *`async` functions for our endpoints.* They run on the one thread that talks to all clients, so everybody would wait for a search.
- *Several server processes.* Each would have its own copy of every collection, and their changes would drift apart.
- *A request that deletes a collection.* Without passwords, a wrong request should not be able to delete files. Its folder can be deleted by hand.
- *Passwords.* The server listens on 127.0.0.1 only, so other computers cannot reach it.

## The corpus of the RAG app (step 30)

A corpus is the collection of texts that the app searches. Ours is titles and abstracts of machine learning papers from arXiv (`apps/rag/corpus.py`), with
authors, date, main category and link, because an answer has to name its sources and a search should be able to filter by year and topic.

**Which papers: the same number from every quarter.** arXiv lists 1,246 papers in our six categories for June 2017 and 6,023 for June 2023. In a plain random sample a
filter on an old year would find little. So we split by quarter first and then sample in each one (stratified sampling). The price: the corpus says nothing about how the
number of papers grew.

**Within a quarter: six small requests, not one large one.** arXiv sends papers by date, so 120 in one block would be the work of a few days at most, and in the week of a
conference deadline many of them would be about the same things. The quarter is cut into six equal parts, and each part gives 20 papers from a random moment on. The moments
depend on the seed only. They are never in the last three days of a part, so that a weekend cannot leave too few papers. Still, 20 papers that follow each other are not 20
independent draws. *Not chosen:* 120 requests for one paper each, which would take hours.

**What came out:** 5,200 papers, exactly 120 from every quarter from 2016 to September 2026 and the 40 chosen by hand. The 120 come from 6 to 11 different days. The main category is cs.CV
for 1,420 of them, cs.LG 1,120, cs.CL 747, cs.AI 347, stat.ML 270 and cs.IR 141. The other 1,155 have another main category, such as eess.IV or cs.RO, and name one of our six as a further
one. An abstract has 168 words in the middle and 333 at most. About 9% contain formulas in LaTeX, which we keep as they are.

**40 well-known papers were added by hand** (Attention Is All You Need, BERT, HNSW, ...), so that there are questions whose answer everybody can check. They are not a sample, and an
evaluation that asks only about them would say little about the rest. Their titles are written next to their numbers and compared before the long download begins.

**The same corpus for everybody.** A choice is written to `apps/rag/arxiv_ids.txt` with the version of every paper (`1706.03762v7`), and arXiv sends exactly that version. The list is
in git, the texts are not. Downloading by the list gave a file that was byte for byte the same as the first one. *Not chosen:* only the seed. Papers are withdrawn or get another category, so the same request can give other papers next year.

**The year is that of the first version.** arXiv also gives the date of the last update. A paper from 2009 that we looked at was updated in October 2026.

**What is left out:** withdrawn papers, abstracts of fewer than 30 words, and papers whose title came before. A withdrawn paper often keeps its abstract, and only the comment of the
authors says so. Each request asks for five papers more than needed to replace them.

**A download that can be interrupted.** Every answer is written to a progress file at once, one line with the request it belongs to. The next run reads the file and asks only for the
rest. A line that was not finished is cut off. The corpus itself is written at the end, under another name first, so a half-finished one never looks like a complete one.

**Being a good guest.** arXiv allows one request every three seconds. We count from the end of an answer, and wait twice as long after every failure. arXiv
sometimes finds papers but sends none, which counts as a failure too.

*Not chosen:*

- *Datasets on Hugging Face.* The complete one is 2.7 GB, and its filter service did not answer some of our requests. A small one has no dates and no categories.
- *Our own PDFs.* Getting clean text out of a PDF is a project of its own.
- *A package for arXiv, or for reading feeds.* The answer is a small XML file, and Python reads it.

## Chunking (step 31)

A chunk is the piece of text that gets one vector. `apps/rag/chunking.py` cuts every abstract into chunks of whole sentences. A token is the unit that a language model reads: a common
word is one, a rare word is cut into several ("quantization" is `quan ##ti ##zation`). Our abstracts have 1.39 tokens per word.

**At most 256 tokens, all included.** The plan was 300. But MiniLM, our embedding model, reads 256 and drops the rest without a warning. With their title, 44% of our papers are longer. They
would lose 50 tokens in the middle and up to 350, always at the end, where the results are. The 256 include the title and the two special tokens that the model puts around every text.
MiniLM was trained on texts of up to 128 tokens, so smaller chunks could turn out better. Step 35 will compare them.

**Whole sentences.** Half a sentence says little, and it looks bad as a source under an answer. A full stop does not always end one: a plain rule goes wrong in 370 of 5,200 abstracts, mostly after
"e.g.", "i.e." and "et al.". So a short list of abbreviations is excepted, and a border needs a capital letter, a digit or a sign after it. Some borders are missed, for example before "k-means". That
only makes a piece larger. A sentence that is longer than a whole chunk is cut at a space near its middle. Our longest one has 189 tokens, so this never happened here.

**Overlap: the last sentences of a chunk, up to 50 tokens, also begin the next one.** A thought that crosses the border is then complete in one of them. The
overlap has 30 tokens in the middle. At 615 of our 2,355 borders (26%) there is none, because the last sentence alone has more than 50 tokens or the next one would not fit any more. We keep that:
allowing more would repeat more text, and the title is in both chunks anyway. Whether another overlap finds more is a question for step 35.

**Chunks of similar size.** Filling them one after the other leaves a small rest at the end. Seven sentences of 35 tokens with room for 240 give 210 and 70, and half of the 70 are repeated. So we look
for the smallest limit that needs no more chunks, by bisection. Here it is 140, and it gives 140 and 140. In our corpus plain filling leaves 276 papers with a chunk of under 60 tokens, and
balancing leaves 2. The limit never goes below the longest sentence plus the overlap, or the chunks would become even at the cost of the overlap.
Bisection needs that a smaller limit never gives fewer chunks. With overlap that is not always so, but the result is valid all the same, only perhaps not the most even one. It never happened in
the corpus.

**The title stands in front of every chunk** when it is embedded. "Our method is twice as fast" says nothing without it. It costs 14 tokens in the middle. A person and the language model
get the text without it, because they see the title anyway.

**Counting with MiniLM's own tokenizer.** Every sentence is counted once, and a chunk has the sum. That is exact, because this tokenizer cuts at spaces first. We compared the sum with a count of the
whole text for all 7,555 chunks. Its file has a trap: it is set to cut and to fill every text to exactly 128 tokens, and every count would be 128. We switch both off. The version of the file is fixed.

**What came out:** 7,555 chunks from 5,200 papers. 2,903 papers have one chunk, 2,240 have two, 56 have three and 1 has four. They have 53 to 256 tokens, 184 in the middle.

*Not chosen:*

- *Fixed windows of 256 tokens.* The simplest way, but they cut sentences in half.
- *One vector per sentence.* It loses what "it" stands for, and gives about seven times as many vectors as papers.
- *Cutting where the meaning changes.* It needs a vector for every sentence first, and an abstract mostly has one topic.
- *A package for finding sentences.* It would probably do better on "etc." and "U.S.", but a missed border does little harm here.

## Embedding and the collection (step 32)

An embedding is a vector that stands for the meaning of a text. Texts about similar things get vectors that point in similar directions. `apps/rag/embed.py` makes them with MiniLM
(`all-MiniLM-L6-v2`), a small network that others have trained, and `apps/rag/index.py` puts them into VectorForge.

**From tokens to one vector.** The network gives a vector of 384 numbers for every token. We average them (mean pooling), because the model was trained to be used that way, and scale the result to
length 1. The texts of a batch are filled up to the same length with empty tokens (padding), and the network computes numbers for those too. They must not count. For "fast" = (1, 0),
"search" = (0, 1) and padding = (8, 0), the average of the two words points to (0.71, 0.71), and with the padding to (0.99, 0.11). Nothing would warn us: a text would simply get another vector
depending on what it shares a batch with. A test compares every text alone and in batches of all sizes.

**Without the package sentence-transformers.** It is allowed, and it does all of this. But it installs scikit-learn and SciPy, whose clustering and search functions are forbidden here. We want to be able to say
that they are not even installed. So `transformers` runs the network, and the averaging is ours. On 40 chunks the result differs from the reference code on the page of the model by at most 0.0000001.

**Texts of similar length share a batch,** or the padding would cost as much as real tokens. Batches of 8, because larger ones are not faster on a processor (E18).

**Nothing is cut off silently.** A text of more than 256 tokens is an error. The chunks are never longer (step 31), so this protects against long questions.

**HNSW with cosine, built from a brute-force collection.** `make_collection` inserts everything and then calls `build`. That works for every index, also for IVF and PQ, which have to see
all vectors first. At 7,555 chunks HNSW is not needed: brute force takes less than 1 ms, and embedding the question some 5 ms. The app uses HNSW because it can grow, and because comparing the two is
part of the demo.

**Everything about a chunk is metadata, also its text.** So there is one folder and one lookup, and a chunk can never be shown with the text of another one.
*The price:* the metadata takes 36 MB for 8 MB of data, three times as much as the vectors. The table is sorted by value and its second index has every value again, which is right for a year and wasteful for
a text of 1,000 characters. Without the texts it would be 7 MB. *Possible later improvement:* keep long texts in a table of their own, without sorting them.

**People see the cosine, where 1 is closest.** Inside, everything stays a distance.

**What the first questions showed.** For "attention mechanism", three of the first five results are about transformers. The first two are about human attention and the attention of drivers, and
"Attention Is All You Need" comes at place 256. HNSW returned exactly what a comparison with all vectors returns, so this is how MiniLM understands these two words. "Self-attention in transformer networks" gives
five fitting chunks. A search by meaning does not know which paper is famous, and it does not look for the exact words. Step 35 measures how often the right paper is found.

*Not chosen:*

- *A larger embedding model.* Better ones exist, but they are several times slower without a graphics card.
- *A sum or the largest value instead of the mean, or the vector of the first token.* Other models use them. This one was trained with the mean.
