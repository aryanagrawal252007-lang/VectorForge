# VectorForge experiments

Every retrieval feature is measured when it is built. Each entry gives the question, the setup,
the command to reproduce it, the result, and what it shows. Scripts are in `benchmarks/`, raw
numbers in `benchmarks/results/`, plots in `benchmarks/plots/`.

**Methodology used by every bench.** Fixed seeds; one warm-up call before timing;
`time.perf_counter`; mean and p95 reported; outputs checked for correctness before they are
timed. **BLAS is pinned to one thread** (`OPENBLAS_NUM_THREADS=1`, set at the top of each
script): our approximate indexes search with single-threaded Python, so a multi-threaded brute
force would mix "better algorithm" with "more cores", and on this laptop OpenBLAS's default of
16 threads made small matrix multiplies up to 15x slower (see E2). Thread scaling is its own
experiment (step 23). Machine for all entries: 13th Gen Intel Core i7-1360P (16 logical CPUs,
performance + efficiency cores), Python 3.14.4, NumPy 2.5.5, OpenBLAS 0.3.34.

## E1. Top-K selection vs a full sort (step 8)

**Question.** How much faster is `topk` (argpartition → tie repair → sort only K) than sorting
all N scores, how does that change with N and K, and what do deterministic ties cost?

**Setup.** One row of N random float32 scores in [0, 1), standing in for one query's distances,
seed 0. N = 1K, 10K, 100K, 1M; K = 1, 10, 100. Each timing: one warm-up call, then 200 / 100 /
30 / 10 runs for N = 1K / 10K / 100K / 1M; mean and p95 reported. Every method's output is
checked against the full sort before it is timed. Machine: 13th Gen Intel Core i7-1360P,
16 logical CPUs, Python 3.14.4, NumPy 2.5.5.

**Command.** `python benchmarks/bench_topk.py` (about 12 s) →
`benchmarks/results/topk.csv`, `benchmarks/plots/topk_speedup.png`.

**Result** (K = 10, mean time per call in ms; K = 1 and K = 100 are within ~10%, see the CSV):

| N | argsort | stable argsort | **topk** | argpartition, no tie repair | topk vs argsort | topk vs stable argsort |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.023 | 0.025 | **0.031** | 0.011 | 0.8× | 0.8× |
| 10,000 | 0.27 | 0.94 | **0.081** | 0.038 | 3.3× | 11.7× |
| 100,000 | 3.49 | 12.76 | **0.41** | 0.25 | 8.6× | 31.4× |
| 1,000,000 | 51.5 | 164.3 | **5.78** | 4.93 | 8.9× | 28.4× |

"Stable argsort" is the fair baseline: it returns exactly what `topk` returns, including which
tied index wins. Plain argsort is faster but does not guarantee the tie order.

![Top-K selection: time per call and speedup](benchmarks/plots/topk_speedup.png)

**First version and fix.** Without a small-N path, `topk` took 0.049 ms at N = 1K, 0.5× plain
argsort. Cause: a fixed ~40 µs per call from about a dozen small NumPy calls, measured even on
10 scores (argsort: 1.8 µs). Stable argsort vs `topk` crossed over between N = 1,000 (27 vs 50 µs)
and N = 2,000 (86 vs 51 µs), so rows with N ≤ 1,024 now use one stable sort directly. N = 1K went
from 0.049 to 0.031 ms.

**What it shows.**
- Partitioning beats sorting from about N = 2K and reaches ~9× over plain argsort and ~30× over
  the stable sort that gives the same deterministic answer. K hardly matters: sorting at most 100
  items is negligible next to the O(N) partition.
- The speedup levels off (8.6× at 100K, 8.9× at 1M) instead of growing with log N. Likely cause,
  not yet verified: at 1M the scores (4 MB) plus argpartition's index array (8 MB) no longer fit
  in the CPU cache, so both methods wait on memory (`topk` took 14× longer for 10× more data).
- Deterministic ties cost one extra comparison pass: `topk` takes 1.2× (1M) to 1.6× (100K) the
  time of argpartition without the tie repair.
- Below about 1K scores nothing beats one sort; `topk` stays within ~6 µs of the stable sort.

**Limits.** One query at a time (1-D); batched (Q, N) top-K is measured with `FlatIndex` in
step 9. Random scores have almost no ties, so the per-row repair loop for duplicate distances is
not timed here. One machine; repeated runs differ by up to ~10% (argsort at 1M: 54.6 vs 51.5 ms).

**Correction found in E2.** The small-N fast path was tuned on single rows only. In a batch the
partition path's fixed cost is paid once for all rows, so it wins from 2-3 rows on: 100 rows of
1,000 scores took 67 µs/row with the stable sort and 9.9 µs/row partitioned. The fast path now
applies to a single row only. The table above (single rows) is unaffected.

## E2. The brute-force baseline: FlatIndex (step 9)

**Question.** How fast is exact search as N and D grow, for each metric, and how much does
answering a batch of queries in one matrix multiply help over one query at a time? Every
approximate index's speedup will be measured against these numbers.

**Setup.** Gaussian random float32 vectors and 100 Gaussian queries, seed 0; N = 1K, 10K, 100K;
D = 32, 128, 384; metrics l2, cosine, dot; k = 10. *Single*: 100 separate `search` calls, each
timed. *Batch*: one `search_batch` call for all 100 queries, repeated 20 times, time per query =
call time / 100. Build time and memory (`index.nbytes`: vectors, ids, stored norms and the
id dict) recorded too. BLAS: 1 thread. Since step 11 this runs through the evaluation harness,
which also checks recall@1/10/100 against independently computed ground truth: 1.000 for all
27 configurations. The table below is from that run (the first run, before the harness,
differed by at most ~15%).

**Command.** `python benchmarks/bench_flat.py` (about 1 min) →
`benchmarks/results/flat.csv`, `benchmarks/plots/flat_qps.png`.

**Result** (metric l2; cosine and dot are within ~25% of these, mostly run-to-run noise; see CSV):

| N | D | single query (ms) | batch (ms / query) | single QPS | batch QPS | batch gain | memory |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 32 | 0.105 | 0.012 | 9,484 | 86,750 | 9.1× | 0.2 MB |
| 10,000 | 32 | 0.201 | 0.087 | 4,965 | 11,480 | 2.3× | 2.3 MB |
| 100,000 | 32 | 1.24 | 0.87 | 808 | 1,149 | 1.4× | 26 MB |
| 1,000 | 128 | 0.112 | 0.015 | 8,949 | 66,436 | 7.4× | 0.6 MB |
| 10,000 | 128 | 0.330 | 0.111 | 3,031 | 9,024 | 3.0× | 6.2 MB |
| 100,000 | 128 | 4.00 | 1.18 | 250 | 848 | 3.4× | 64 MB |
| 1,000 | 384 | 0.165 | 0.024 | 6,074 | 41,392 | 6.8× | 1.7 MB |
| 10,000 | 384 | 0.835 | 0.193 | 1,198 | 5,189 | 4.3× | 16 MB |
| 100,000 | 384 | 11.43 | 2.11 | 87 | 474 | 5.4× | 166 MB |

Build (a copy into the store plus norms) took at most 0.2 s (100K × 384).

![Brute-force QPS vs N, single vs batched](benchmarks/plots/flat_qps.png)

**Two problems this bench uncovered, and their fixes.**
1. *Batched top-K used the wrong path.* The small-N fast path from E1 sent batches of short rows
   to a stable sort (67 µs/row) instead of partitioning (9.9 µs/row). Fixed: fast path for single
   rows only. Batched QPS at N = 1K, D = 32 went from about 10K to 80K.
2. *BLAS threading.* With OpenBLAS's default 16 threads, the same 100-query multiply took:

   | | 16 threads (default) | 1 | 4 | 8 |
   |---|---:|---:|---:|---:|
   | N = 1K, D = 384 | 5.77 ms | 1.35 ms | 0.39 ms | 0.54 ms |
   | N = 10K, D = 384 | 9.91 ms | 14.19 ms | 3.70 ms | 5.05 ms |
   | N = 100K, D = 384 | 44.2 ms | 140.1 ms | 44.6 ms | 55.1 ms |

   Starting and synchronising 16 threads (including slower efficiency cores) costs more than small
   multiplies save. All benches now pin BLAS to one thread (see Methodology). The first run also
   used only 5 batch repeats and produced one 2x outlier; now 20.

**What it shows.**
- **Cost grows linearly with N × D once the data is large.** At D = 384, 10K → 100K vectors made a
  single query 13.7x slower; at N = 100K, D 128 → 384 made it 2.9x slower. A single query at
  100K × 384 reads 154 MB of vectors in 11.4 ms (≈13 GB/s): it is limited by memory bandwidth,
  not arithmetic.
- **Small N has a floor of ~0.1 ms per single query**: Python plus about 20 small NumPy calls,
  whatever the data size. Batching shares that cost, so batches win most at N = 1K (7-10x).
- **Batching helps most when D is large**: one matrix multiply reuses each stored vector for all
  100 queries (5.4x at 100K × 384). At D = 32 the O(N) top-K per query dominates and batching
  cannot share it (1.4x at 100K × 32).
- **The metric hardly matters**: all three are one matrix multiply plus cheap elementwise work.
- **The bar to beat**: at 100K × 128, 250 queries/s one at a time and 848 batched; at 100K × 384,
  87 and 474. An approximate index is only worth it if it is much faster at high recall.

**Limits.** Random Gaussian data has no structure (worst case for approximate indexes later,
irrelevant to brute-force cost). One machine, one BLAS thread. Laptop background load causes p95
spikes (first run, dot at 100K × 128: p95 10.6 ms against a 5.2 ms mean). The batch size is fixed at 100.

## E3. The evaluation harness on random vs clustered data (step 11)

**Question.** (1) Through the new harness, does brute force find every true neighbour on both
kinds of synthetic data? (2) What does caching ground truth save? (3) Is the clustered data
really different from random data, in the way approximate indexes will care about?

**Setup.** `make_random` (Gaussian) and `make_clustered` (100 Gaussian clusters, centres
~ N(0, I), spread 0.5); N = 1K, 10K, 100K; D = 128; 1,000 fresh queries; l2; seed 0; k = 10.
Ground truth: top 100 per query, from `metrics.distance` + a full stable sort, independent of
FlatIndex. "Relative contrast" per query = median distance to all stored vectors / nearest
distance (200 queries). BLAS: 1 thread.

**Command.** `python benchmarks/bench_harness.py` (about 1 min) →
`benchmarks/results/harness.csv`, `benchmarks/plots/harness_datasets.png`.

**Result.**

| data | N | recall@1 / @10 / @100 | mean ms | p95 ms | ground truth: compute | from cache | contrast |
|---|---:|---|---:|---:|---:|---:|---:|
| random | 1,000 | 1.000 / 1.000 / 1.000 | 0.156 | 0.300 | 0.10 s | 6.2 ms | 1.20 |
| random | 10,000 | 1.000 / 1.000 / 1.000 | 0.368 | 0.495 | 1.46 s | 8.2 ms | 1.25 |
| random | 100,000 | 1.000 / 1.000 / 1.000 | 3.96 | 4.30 | 14.98 s | 55.6 ms | 1.30 |
| clustered | 1,000 | 1.000 / 1.000 / 1.000 | 0.114 | 0.124 | 0.08 s | 2.3 ms | 2.43 |
| clustered | 10,000 | 1.000 / 1.000 / 1.000 | 0.385 | 1.014 | 1.12 s | 6.7 ms | 2.59 |
| clustered | 100,000 | 1.000 / 1.000 / 1.000 | 4.51 | 5.01 | 14.77 s | 56.8 ms | 2.68 |

![Relative contrast, latency and ground-truth time, random vs clustered](benchmarks/plots/harness_datasets.png)

**What it shows.**
- **The Check holds at scale**: recall 1.000 at every N, for @1, @10 and @100, on both kinds of
  data, against a ground truth computed by a different code path. 8 deliberately broken copies
  of the harness (unstable sort, wrong denominator, padding counted as a hit, ...) were each
  caught by the tests.
- **Caching pays for itself immediately**: 15 s vs 56 ms at 100K (270x). Most of the 15 s is the
  full stable sort (1,000 x ~13 ms, as in E1). At 1M it would be several minutes per dataset, and
  the IVF sweep (step 14) reuses one ground truth for every (nlist, nprobe) setting. The cached
  time is mostly hashing the data for the key (51 MB at 100K).
- **The clustered data has the structure approximate indexes exploit**: its nearest neighbour is
  2.4-2.7x closer than a typical point, against 1.2-1.3x for random data; the distributions do not
  overlap. On random data an index has nowhere to look first; on clustered data it does.
- **Brute force is blind to that structure**: latency is the same on both (differences of
  10-15% here are within run-to-run noise; E2 saw up to 25%). Any speed difference between the
  two datasets later comes from the approximate index, not the data size.

**Limits.** l2 only (all three metrics are checked in the tests and in E2). One clustered setting
(100 clusters, spread 0.5): real embeddings are less cleanly separated, so recall on them will
sit between these two cases. The 1K timings are sub-millisecond and the noisiest.

## E4. k-means from scratch: seeding, k, and training on a sample (step 12)

**Question.** (1) With k = the true number of clusters, how do random seeding, k-means++ and
greedy k-means++ compare? (2) How do build time and inertia grow with k? (3) How much time does
training on a sample save, and what does it cost in inertia on all points?

**Setup.** Clustered data as in E3 (N = 100K, D = 128, 100 Gaussian clusters, spread 0.5; the
script keeps the true centres) and Gaussian random data of the same size; seed 0; `tol` 1e-4,
`max_iter` 25; BLAS 1 thread. *Ideal* inertia = N x spread^2 x D = 3.2M (every point with its own
true centre). *Seeds cover*: true clusters holding at least one seed. *Found*: the number of
distinct final centroids that are the nearest centroid of at least one true centre (each true
centre is matched to its nearest final centroid; true clusters sharing a centroid count once, so
100 means every true cluster got a centroid of its own).

**Command.** `python benchmarks/bench_kmeans.py` (about 2 min) →
`benchmarks/results/kmeans.csv`, `benchmarks/plots/kmeans.png`.

**Result 1: seeding, k = 100** (mean of 5 seeds):

| init | seeding s | total s | iterations | inertia / ideal | seeds cover | found |
|---|---:|---:|---:|---:|---:|---:|
| random | 0.00 | 0.85 | 4.6 | 1.573 | 62.4 | 83.2 |
| k-means++ | 0.44 | 1.10 | 4.6 | 1.399 | 79.0 | 87.2 |
| greedy k-means++ | 1.24 | 1.86 | 3.4 | **1.069** | **97.0** | **97.4** |

**Result 2: k sweep** (greedy k-means++, all 100K points):

| k | clustered: s | iterations | inertia / inertia at k = 1 | random: s | iterations | inertia / k = 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.84 | 9 | 0.825 | 0.79 | 9 | 0.973 |
| 64 | 1.41 | 4 | 0.440 | 2.10 | 14 | 0.952 |
| 256 | 7.33 | 9 | 0.201 | 8.99 | 17 | 0.926 |
| 1024 | 29.31 | 12 | 0.195 | 30.18 | 14 | 0.891 |

**Result 3: training sample** (clustered, k = 256, inertia measured on all 100K points):

| sample | points per centroid | s | inertia / full |
|---:|---:|---:|---:|
| 10,000 | 39 | 0.73 | 1.019 |
| 25,000 | 98 | 1.58 | 1.008 |
| 50,000 | 195 | 3.74 | 1.003 |
| 100,000 | 391 | 7.19 | 1.000 |

![k-means: seeding, k sweep and sample size](benchmarks/plots/kmeans.png)

**What it shows.**
- **Seeding largely decides the answer; Lloyd recovers some missed clusters, not all.** All
  three curves flatten within 2-4 iterations, at different heights. Lloyd does recover part of
  what the seeds missed: random seeds cover 62.4 clusters and end with 83.2 found, k-means++
  79.0 and 87.2. But neither gets close to 100 (inertia 1.57x and 1.40x ideal): a centroid only
  moves to the mean of the points nearest to it, so it is rarely pulled across the empty space
  into a far cluster that got no seed. Greedy seeding starts at 97.0 and ends at 97.4.
- **Plain k-means++ is much weaker in 128-D than the 1-D textbook picture.** Inside one cluster
  two points are ~2 x 0.25 x 128 = 64 apart (squared); across clusters ~288. A point in an unseeded
  cluster is only ~4.5x likelier to be picked, so with 90 clusters seeded the next pick lands in a
  new one only ~1/3 of the time: seeds cover 79 of 100 (random sampling: 62, theory 63.4). The same
  weakness made 3 of 200 runs on three easy 2-D blobs stop with one centroid between two blobs.
- **Greedy k-means++ fixes it** (2 + ln k candidates per step, keep the one that lowers total D^2
  most): seeds cover 97 of 100 clusters (97.4 found), inertia 1.07x ideal against 1.40x, and
  0 of 200 bad runs on the blobs.
  Its seeding costs 2.8x plain (not 7x: all candidates are scored in one BLAS call that reads the
  data once), and it needs fewer Lloyd iterations (3.4 vs 4.6), so total time is 1.7x. Made the
  default.
- **Inertia vs k is the "elbow"**: clustered data drops to 0.20 by k = 256 and stays there. 0.20 is
  exactly the noise share of the variance (32 of 160 per point: spread^2 D vs centre spread D +
  noise); past the true 100 clusters, extra centroids only split noise. Random data has no elbow:
  even 1,024 centroids leave 89% of the variance.
- **Build time grows ~linearly with k** (0.8 s → 29 s for 64x more centroids), since both seeding
  and each Lloyd iteration are O(NkD).
- **A sample is almost free in quality**: 39 points per centroid (FAISS's minimum) is 9.9x faster
  for 1.9% more inertia; 98 per centroid is 4.6x faster for 0.8%. At 1M vectors this is what makes
  training IVF's nlist = 1,024 cells take seconds instead of minutes.

**Limits.** Synthetic, cleanly separated clusters; real embeddings have uneven, overlapping
clusters, where seeding matters less and the elbow is blurred. Timings vary by up to ~30%
between runs on this laptop: during the run reported here two browsers were open and 3.8 GB was
in swap, and an earlier run of the same script was 15-30% faster (k = 1,024: 22.5 s vs 29.3 s)
with identical inertia, clusters found and iterations (all seeds are fixed). One seed for the k and sample
sweeps (seeding results use 5). Iteration counts are small because `tol` = 1e-4 stops as soon as
an iteration improves inertia by less than 0.01%. Greedy seeding is not free at large k: at
k = 1,024 it took 12.2 s on its own (plain k-means++: 4.5 s; both measured separately, in a
quieter moment), a large part of the 29 s total above; training on a sample shrinks it in
proportion.
