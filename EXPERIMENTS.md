# VectorForge experiments

Every retrieval feature is measured when it is built. Each entry gives the question, the setup,
the command to reproduce it, the result, and what it shows. Scripts are in `benchmarks/`, raw
numbers in `benchmarks/results/`, plots in `benchmarks/plots/`.

**Methodology used by every bench.** Fixed seeds; one warm-up call before timing;
`time.perf_counter`; mean and p95 reported; outputs checked for correctness before they are
timed. **BLAS is pinned to one thread** (`OPENBLAS_NUM_THREADS=1`, set at the top of each
script, before NumPy is imported: OpenBLAS reads it only then, see E8): our approximate indexes
search on a single thread, so a multi-threaded brute force would mix "better algorithm" with "more
cores", and on this laptop OpenBLAS's default of 16 threads made small matrix multiplies up to 15x
slower (see E2). Thread scaling is its own experiment (step 23). Machine for all entries: 13th Gen Intel Core i7-1360P (16 logical CPUs,
performance + efficiency cores), Python 3.14.4, NumPy 2.5.5, OpenBLAS 0.3.34. **Since E5, runs are
made with the browsers closed**: with swap full, brute force's batched search ran at half speed
(E5, Measurement noise).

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

## E5. IVF parameter sweep: nlist x nprobe at 1K, 10K and 100K (step 14)

**Question.** (1) How do recall and speed trade off as nprobe grows, for each nlist, and why do
the curves bend? (2) For recall@10 >= 0.90, 0.95 and 0.99, which setting is fastest, and how much
faster than brute force is it, one query at a time and batched? (3) How do build time and memory
grow with nlist and N? (4) Were the predictions made before the run right?

**Setup.** The data of E3: `make_clustered` (100 clusters, spread 0.5) and `make_random`;
N = 1K, 10K, 100K; D = 128; 1,000 queries; l2; seed 0; k = 10. nlist = 64, 256, 1024 (1024
skipped at 1K: more cells than vectors) x nprobe = 1, 2, 4, 8, 16, 32, 64: 112 settings. Each IVF
is trained once (greedy k-means++ on min(N, 256 x nlist) points) and measured at every nprobe
through the harness. *Single*: 1,000 searches one at a time. *Batched*: one `search_batch` of all
1,000 queries; 10 timed calls for brute force (the baseline of every speedup), 3 for IVF (1 for
the 4 settings per dataset that scan over 20K vectors per query, whose calls take 3-13 s). *Scanned*: mean
vectors scanned per query. Every measured recall@10 matched the recall curve of `bench_ivf.py`
(one ranking of all cells) within 1e-3; the curve also says how many probes a target needs when
64 are not enough. BLAS: 1 thread. Browsers closed (see Measurement noise).

**Command.** `python benchmarks/bench_ivf_sweep.py` (about 10 min) →
`benchmarks/results/ivf_sweep.csv`, `ivf_sweep_curves.csv`, `ivf_sweep_builds.csv`;
`benchmarks/plots/ivf_sweep.png` (single), `ivf_sweep_batch.png`, `ivf_build.png`.
`--replot` redraws the plots and tables from the CSVs without measuring.

**The baseline: brute force in this run** (clustered / random):

| N | single query, ms | batched, QPS | gain from batching |
|---:|---:|---:|---:|
| 1,000 | 0.065 / 0.063 | 123,138 / 121,462 | 8.0x / 7.6x |
| 10,000 | 0.165 / 0.171 | 13,589 / 13,114 | 2.2x / 2.2x |
| 100,000 | 2.758 / 2.747 | 1,302 / 1,369 | 3.6x / 3.8x |

At 1K the step 14 lesson said 0.03 ms, which was wrong: that counted only the arithmetic (0.014 ms
for the distances, 0.018 ms for top-K), not the ~0.035 ms of fixed Python cost per call (checking
input, padding, mapping rows to ids). E2 measured 0.112 ms with the same code on a busier machine.

**Result 1: the fastest setting per target** (setting = nlist/nprobe; speedup over brute force on
the same data and N). The fastest batched setting can differ from the fastest single one:

| data | N | target | single: setting | recall@10 | scanned | ms | speedup | batched: setting | QPS | speedup |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| clustered | 1,000 | 0.90 | 64/2 | 0.917 | 102 | 0.046 | 1.4x | 256/4 | 50,289 | 0.4x |
| clustered | 1,000 | 0.95 | 256/8 | 0.985 | 36 | 0.053 | 1.2x | 256/8 | 45,561 | 0.4x |
| clustered | 1,000 | 0.99 | 256/16 | 0.997 | 74 | 0.058 | 1.1x | 256/16 | 36,879 | 0.3x |
| clustered | 10,000 | 0.90-0.99 | 64/1 | 1.000 | 210 | 0.058 | 2.8x | 256/2; 256/4 | 40,571; 31,957 | 3.0x; 2.4x |
| clustered | 100,000 | 0.90 | 1024/8 | 0.926 | 856 | 0.218 | **12.6x** | 1024/8 | 7,038 | **5.4x** |
| clustered | 100,000 | 0.95, 0.99 | 256/4 | 1.000 | 1,630 | 0.240 | **11.5x** | 1024/16 | 4,939 | **3.8x** |
| random | 1,000 | 0.90 | 64/32 | 0.922 | 734 | 0.115 | 0.5x | 64/32 | 11,503 | 0.1x |
| random | 1,000 | 0.95, 0.99 | 64/64 | 1.000 | 1,000 | 0.148 | 0.4x | 64/64 | 8,548 | 0.1x |
| random | 10,000 | 0.90-0.99 | 64/64 | 1.000 | 10,000 | 0.577 | 0.3x | 64/64 | 1,953 | 0.1x |
| random | 100,000 | 0.90-0.99 | 64/64 | 1.000 | 100,000 | 12.923 | 0.2x | 64/64 | 78 | 0.1x |

(Clustered 10K batched: 256/2 is fastest for 0.90, 256/4 for 0.95 and 0.99.) On random data only
"open (almost) every cell" reaches 0.90, which is slower than brute force.

**Result 2: the smallest nprobe reaching each target, per nlist**, with speedup single / batched.
*Not reached*: no nprobe up to 64 gets there; the recall curve gives the nprobe it would need.

| data | N | nlist | recall@10 >= 0.90 | >= 0.95 | >= 0.99 |
|---|---:|---:|---|---|---|
| clustered | 1,000 | 64 | 2: 1.4x / 0.4x | 8: 1.0x / 0.2x | 16: 0.8x / 0.2x |
| clustered | 1,000 | 256 | 4: 1.3x / 0.4x | 8: 1.2x / 0.4x | 16: 1.1x / 0.3x |
| clustered | 10,000 | 64 | 1: 2.8x / 2.2x | 1: 2.8x / 2.2x | 1: 2.8x / 2.2x |
| clustered | 10,000 | 256 | 2: 2.8x / 3.0x | 4: 2.5x / 2.4x | 4: 2.5x / 2.4x |
| clustered | 10,000 | 1024 | 8: 1.6x / 2.3x | 8: 1.6x / 2.3x | 16: 1.5x / 1.8x |
| clustered | 100,000 | 64 | 1: 9.1x / 2.8x | 1: 9.1x / 2.8x | 1: 9.1x / 2.8x |
| clustered | 100,000 | 256 | 4: 11.5x / 3.7x | 4: 11.5x / 3.7x | 4: 11.5x / 3.7x |
| clustered | 100,000 | 1024 | 8: 12.6x / 5.4x | 16: 9.7x / 3.8x | 16: 9.7x / 3.8x |
| random | 1,000 | 64 | 32: 0.5x / 0.1x | 64: 0.4x / 0.1x | 64: 0.4x / 0.1x |
| random | 1,000 | 256 | 64: 0.5x / 0.1x | not reached (needs 79) | not reached (needs 112) |
| random | 10,000 | 64 | 64: 0.3x / 0.1x | 64: 0.3x / 0.1x | 64: 0.3x / 0.1x |
| random | 10,000 | 256 | not reached (needs 120) | not reached (needs 148) | not reached (needs 194) |
| random | 10,000 | 1024 | not reached (needs 206) | not reached (needs 286) | not reached (needs 456) |
| random | 100,000 | 64 | 64: 0.2x / 0.1x | 64: 0.2x / 0.1x | 64: 0.2x / 0.1x |
| random | 100,000 | 256 | not reached (needs 155) | not reached (needs 186) | not reached (needs 230) |
| random | 100,000 | 1024 | not reached (needs 508) | not reached (needs 644) | not reached (needs 837) |

**Result 3: build time and memory.** Memory depends only on N and nlist; cell sizes are
min / median / max vectors per cell.

| N | nlist | trained on | cells, clustered | cells, random | build s, clustered / random | IVF MB | over brute force |
|---:|---:|---:|---|---|---:|---:|---:|
| 1,000 | 64 | 1,000 | 7 / 13 / 86 | 1 / 11 / 67 | 0.01 / 0.01 | 0.69 | 7.8% |
| 1,000 | 256 | 1,000 | 1 / 3 / 14 | 1 / 2 / 29 | 0.03 / 0.03 | 0.79 | 23.6% |
| 10,000 | 64 | 10,000 | 87 / 110 / 468 | 9 / 160 / 206 | 0.07 / 0.11 | 6.37 | 3.1% |
| 10,000 | 256 | 10,000 | 2 / 38 / 120 | 1 / 38 / 103 | 0.27 / 0.34 | 6.47 | 4.8% |
| 10,000 | 1024 | 10,000 | 1 / 8 / 59 | 1 / 5 / 82 | 0.89 / 1.13 | 6.87 | 11.3% |
| 100,000 | 64 | 16,384 | 928 / 1,022 / 5,989 | 1,291 / 1,568 / 1,787 | 0.18 / 0.27 | 65.68 | 2.6% |
| 100,000 | 256 | 65,536 | 3 / 365 / 1,027 | 225 / 392 / 452 | 2.50 / 3.15 | 65.78 | 2.7% |
| 100,000 | 1024 | 100,000 | 1 / 96 / 262 | 1 / 102 / 146 | 15.04 / 14.80 | 66.18 | 3.3% |

![Recall@10 against single-query QPS, one curve per nlist](benchmarks/plots/ivf_sweep.png)

![Recall@10 against batched QPS](benchmarks/plots/ivf_sweep_batch.png)

![Build time and memory against nlist](benchmarks/plots/ivf_build.png)

**Predictions made before the run, and what happened.** Predictions 1-11 are from the step 14
lesson; 12 was added before the run, when the plan was approved.

| # | prediction | result | verdict |
|---:|---|---|---|
| 1 | Clustered curves bend sharply (a knee); random ones rise slowly with no knee. | Clustered 100K, nlist 256: recall 0.546, 0.877, 1.000 at nprobe 1, 2, 4; nprobe 8-64 add nothing while the time grows 14x (0.240 → 3.359 ms): the vertical drops at recall 1.0 in the plot. Random 100K, nlist 256: 0.035 → 0.610 over nprobe 1-64, x1.5-1.7 per doubling, still rising at 64. | right |
| 2 | Latency has a floor of about 0.1 ms, even at nprobe 1. | The floor depends on nlist: 0.041 ms with 64 cells and 0.048 ms with 256 (at 1K), 0.091-0.107 ms with 1,024. Ranking the centroids is itself a small brute-force search: 1,024 centroids cost about what brute force over 1,000 vectors costs. | partly: only for nlist 1024 |
| 3 | nlist 64 on clustered data: one or two probes give high recall, each scanning ~1,500 vectors (N / nlist). | Recall 1.000 at nprobe 1 at 10K and 100K (0.898 at 1K, where a cluster holds only ~10 points). But a query scans 2,253 vectors, not 1,562: k-means put 1-6 whole clusters into a cell (928-5,989 vectors), and a query is more likely to land in a big cell, because big cells hold more of the data the queries come from. Random cells are even (1,291-1,787) and scan 1,564, as predicted. | recall right, scan count wrong |
| 4 | nlist 1024 on clustered data needs ~10-20 probes at ~98 vectors each. | 0.926 at nprobe 8, 1.000 at 16, scanning 1,577 vectors (98.6 per probe). | right |
| 5 | A bigger nlist scans fewer vectors for the same recall, but needs more probes and costlier ranking. | At recall 1.000 on clustered 100K: 64/1 scans 2,253 (0.305 ms), 256/4 scans 1,630 (0.240 ms), 1024/16 scans 1,577 (0.285 ms). Once cells are smaller than a cluster (1,000 points), smaller cells barely reduce the scan (a query must open every cell holding its cluster), while ranking 1,024 centroids costs 4x ranking 256. On random 100K at recall ~0.35: 64/8 scans 12,510 (1.455 ms), 1024/64 scans 6,576 (0.803 ms). | right; the middle nlist wins on clustered data |
| 6 | nlist 64 with nprobe 64 (every cell) at 100K is slower than brute force. | 12.4 ms (clustered) and 12.9 ms (random) against 2.75 ms: 4.5-4.7x slower. | right |
| 7 | Build time grows faster than nlist until the sample reaches N: about 0.5, 5 and 25 s at 100K. | 0.18-0.27, 2.50-3.15 and 14.8-15.0 s. The ratios follow the k-means work m x nlist (1 : 16 : 100): x12-14 from 64 to 256 cells, x55-84 from 64 to 1,024. | shape right; measured times 40-65% below my guesses |
| 8 | Memory: about 3% over brute force at 100K; nlist barely matters. | 2.6-3.3% at 100K. But 7.8% and 23.6% at 1K, and 11.3% at 10K with nlist 1024: the centroids (nlist x 128 x 4 B = 32-512 KB) are a fixed cost, negligible next to 64 MB of vectors, not next to 0.64 MB. | right at 100K only |
| 9 | Brute force takes ~0.03 ms at 1K, so IVF loses at 1K whatever the settings. | Brute force takes 0.063-0.065 ms (see the baseline above). IVF wins single queries on clustered data: 1.4x at recall >= 0.90, 1.1x at >= 0.99. It loses batched (0.3-0.4x: brute force answers 1,000 queries with one matrix multiply, 123K QPS) and on random data (0.4-0.5x). | wrong for single queries on clustered data; right otherwise |
| 10 | nlist 256 at 1K (~4 vectors per cell) shows what "too many cells" looks like. | Cells of 1-14 vectors gave low recall per probe (0.507 at nprobe 1) but made each probe almost free: it was the fastest setting for recall >= 0.95 and >= 0.99 on clustered 1K (36 and 74 vectors scanned). The harm shows on random data: 0.95 needs 79 of the 256 cells. | wrong on clustered data |
| 11 | The speedup grows with N (brute force ∝ N, IVF ∝ √N at a fixed recall). | Clustered, recall >= 0.95: 1.2x → 2.8x → 11.5x single, 0.4x → 2.4x → 3.8x batched. From 10K to 100K brute force became 16.7x slower and the best IVF setting 4.1x (√10 ≈ 3.2). Random: no setting reaches 0.90 faster than brute force at any N. | right on clustered data; no speedup at all on random |
| 12 | (Yours) At nlist 1024, nprobe 64 opens only 6% of the cells, so on random data some settings won't reach the target. | Random 100K, nlist 1024: 0.357 at nprobe 64; 0.90 / 0.95 / 0.99 need 508 / 644 / 837 probes (50-82% of the cells). nlist 256 misses all three targets at 10K and 100K too, and 0.95 / 0.99 at 1K. | right, and wider than nlist 1024 |

**What it shows.**
- **Why the curves bend.** Recall at nprobe p is the share of true neighbours whose cell is among
  the p nearest centroids; each probe adds about the same cost. On clustered data the neighbours
  sit in 1-4 cells, so recall saturates (the knee) and every further probe is wasted time. On
  random data they are spread over most cells, so recall creeps up and IVF never beats brute force
  at a useful recall: there is no structure to exploit (relative contrast 1.2-1.3, E3).
- **Why a bigger nlist builds slower.** k-means costs about m x nlist x D per iteration, and
  m = min(N, 256 x nlist) grows with nlist too, plus greedy seeding and assigning all N vectors.
  nlist 1024 at 100K takes 15 s, 5-6x nlist 256, and is not faster at recall >= 0.95.
- **Best settings, clustered 100K:** nlist 256-1024 at nprobe 4-16, 11.5-12.6x faster than brute
  force single and 3.7-5.4x batched. The default nlist = √N (316 at 100K) lies in that range.
- **At 100K, batched speedups are 2-3x smaller than single-query ones.** Brute force gains
  3.6-3.8x from batching there (one matrix multiply), IVF only 1.2-1.5x at its best settings: it
  batches the centroid ranking but still scans query by query. At 10K the two are about equal:
  brute force gains only 2.2x, and in IVF's cheap queries the batched ranking is a large share.
  At 1K brute force gains 8x and IVF cannot keep up.
- **Scanning costs 4-5x brute force per vector**: in settings that scan thousands of vectors,
  103-135 ns per scanned vector at 100K against 27.6 ns, and 58-92 ns against 16.5-17.1 ns at 10K
  (step 13 found the same at nlist 316; small scans are dominated by the fixed cost). At the
  best clustered setting (256/4) scanning is about 70% of the 0.240 ms; scanning at brute force's
  per-vector cost would make it about 2x faster (an estimate from the marginal cost of 104 ns per
  vector between nprobe 1 and 4, not a measurement).
- **Small N: brute force is the simpler and, batched, the faster choice.** At 1K, IVF gains at
  most 1.4x on single queries and loses 2.5-3x batched; at 10K it gains 2.4-3x on clustered data.

**Measurement noise (three runs).** The tables above are from the third run. Run 1: brute force
on clustered 10K measured 5,499 batched QPS, against 12,200-12,900 when remeasured four times:
one of its 3 timed calls was slow. The script now times brute force with 10 calls. Run 2: swap
was full (two browsers open) and the whole run slowed down. Brute force batched fell to 6,612 /
7,145 QPS at 10K and 607 / 782 at 100K, IVF much less, so batched speedups looked up to ~2x better
than they are. That run took 291 s of system time and 77M page faults; run 3, browsers closed,
58 s and 6.5M. The likely cause: each batched brute-force call allocates fresh arrays of tens of
MB (40 MB of distances at 10K, 89 MB per chunk of 223 queries at 100K), and NumPy asks the kernel
for 2 MB "huge pages" for big arrays, which it only gets when memory is free (the same small
script took 308,904 page faults with swap full and 31,430 after the browsers were closed; the
huge-page explanation is not verified). Recall, cell sizes and memory were identical in all three
runs (fixed seeds). Single-query IVF times in run 3 were 6% below run 1 for the median setting
(1-16% for 80% of the settings), and the 100K builds 10-26% faster.

**Limits.** Synthetic data: 100 clean clusters is a best case and random 128-D a worst case;
real embeddings will fall in between (steps 30 and 39). One k-means seed per setting, l2 only,
one machine, a batch of 1,000 queries. Coarse grid: nprobe in powers of two up to 64, three
nlist values (nlist = √N = 316 at 100K was measured in step 13's Check). Quiet-machine timings
still vary by about 5-15% between runs, single settings by more. The 4 slowest settings per
dataset had one timed batched call.

## E6. HNSW neighbour selection: the heuristic vs the M nearest (step 17)

**Question.** On clustered data, does choosing links with the HNSW heuristic (one per direction)
give higher recall@10 than linking to the M nearest ("simple") at the same ef_search, and why?

**Setup.** Clustered 1K and 10K (100 clusters) and random 10K as a control; 128-D, seed 0, 1,000
queries, L2, k = 10. M = 16, ef_construction = 100, one build per rule. Each ef_search is one timed
pass over the queries, searched one at a time. BLAS 1 thread, browsers closed.

**Commands.** `python benchmarks/bench_hnsw_select.py` (2 min) → `results/hnsw_select.csv`,
`results/hnsw_select_builds.csv`, `plots/hnsw_select.png`. The causes (untimed, 1 min):
`python benchmarks/bench_hnsw_select.py --investigate` → `results/hnsw_select_causes.csv`. The lost
neighbours and list lengths (untimed, 1 min): the same with `--check-gaps` →
`results/hnsw_select_lost.csv`, `results/hnsw_select_lengths.csv`.

**Result 1: recall@10 at equal ef_search** (ms per query in brackets):

| ef_search | clustered 10K: heuristic | simple | random 10K: heuristic | simple |
|---:|---:|---:|---:|---:|
| 10 | **0.943** (0.38) | 0.781 (0.36) | 0.357 (0.44) | **0.409** (0.43) |
| 20 | **0.991** (0.50) | 0.836 (0.46) | 0.511 (0.62) | **0.553** (0.60) |
| 40 | **1.000** (0.71) | 0.878 (0.58) | 0.681 (0.95) | **0.701** (0.92) |
| 80 | **1.000** (1.06) | 0.928 (0.78) | 0.835 (1.61) | 0.834 (1.59) |
| 160 | **1.000** (2.05) | 0.966 (1.51) | **0.935** (2.84) | 0.920 (2.80) |

Brute force takes 0.17 ms per query at 10K. On clustered 1K both rules are above 0.98 everywhere;
the heuristic leads by 0.008 at ef_search 10 and 0.001 from 40 on.

![HNSW neighbour selection](benchmarks/plots/hnsw_select.png)

The y-axes differ between the plot's columns: the 1K panels span only 0.983-1.000, the random panels
0.36-0.94. Compare the two rules within a column, not heights across columns.

**Result 2: the graphs.** "Reachable" = nodes a BFS from the entry point reaches.

| Data | Rule | Reachable, layer 0 | Missed, layer 0 | Missed, upper layers | Mean links, layer 0 | Build |
|---|---|---:|---:|---:|---:|---:|
| clustered 1K | heuristic | 100% | 0 | 0 | 13.7 | 1.5 s |
| clustered 1K | simple | 99.90% | 1 | 0 | 24.4 | 1.4 s |
| clustered 10K | heuristic | 100% | 0 | 0 | 14.1 | 19.1 s |
| clustered 10K | simple | 99.61% | 39 | 33 | 24.8 | 14.7 s |
| random 10K | heuristic | 99.57% | **43** | 9 | 18.5 | 25.9 s |
| random 10K | simple | 98.98% | 102 | 49 | 21.2 | 22.1 s |

**Result 3: why simple selection loses on clustered 10K.** Not mainly because of missed nodes: they
are only 0.3% of the true neighbours, while recall@10 is 0.16 lower at ef_search 10. The searches
get stuck in the wrong cluster:

| Clustered 10K, ef_search 10 | heuristic | simple |
|---|---:|---:|
| layer-0 links that lead to another cluster | 29% | 2.6% |
| queries whose layer-0 walk starts in the wrong cluster | 146 | 346 |
| recall@10 when it starts in the query's cluster | 0.944 | 0.986 |
| recall@10 when it starts elsewhere | **0.934** | **0.392** |
| queries whose nearest result is from the wrong cluster | 0 | 151 |

Few links leave a cluster, so the ef nodes in the beam all sit in the wrong one and the stop rule
ends the search. The way out exists, but the walk does not find it.

**So simple keeps improving with ef_search on clustered 10K**: 0.781 at 10, 0.966 at 160, 0.989 at
320 and 0.993 at 640, because a wider beam reaches the few links out of the wrong cluster. "Recall
is 0 whatever ef_search is", as the lesson put it, applies only to true islands: queries whose true
neighbours are all unreachable. No query here is one. The 39 missed nodes cost 30 of the 10,000 true
neighbours, which caps recall@10 at 0.997 for any ef_search.

**Result 4: larger clusters.** With 10 clusters of ~1,000 vectors, a cluster is ten times larger
than ef_construction and the heuristic almost never sees another cluster: in the last 5,000
insertions all 100 candidates came from the node's own. Recall@10 at ef_search 10 / 40 / 160:
heuristic 0.697 / 0.954 / 0.999, simple 0.716 / 0.916 / 0.969. The heuristic still wins from 40 on,
by less, and it now misses 20 nodes. DESIGN.md (step 17) explains why the heuristic guarantees
nothing.

**Result 5: why simple flattens at 0.9989 on clustered 1K.** The missing neighbours are one
unreachable node. From ef_search 80 up to 1,000 (= N), simple loses the same 11 of 10,000 true
neighbours, and all 11 are vector 89, which is in the true top 10 of 11 queries. 1 - 11 / 10,000 =
0.9989. Node 89 has 16 links of its own, but every node it linked to dropped the link back, so
nothing points to it and no ef_search can help. The heuristic's graph reaches every node there, and
its recall reaches 1.000.

**Result 6: on random data, simple is ahead at small ef_search**: by 0.051 at 10, 0.042 at 20 and
0.020 at 40. They tie at 80, and the heuristic leads by 0.015 at 160. Does list length (21.2 vs 18.5
links) explain it? Simple's lead in recall@10, with the lengths made equal in four ways:

| Comparison | Mean links | ef 10 | ef 20 | ef 40 | ef 80 | ef 160 |
|---|---:|---:|---:|---:|---:|---:|
| as built, M = 16 | 21.2 vs 18.5 | +0.051 | +0.042 | +0.020 | -0.002 | -0.015 |
| simple's lists cut or padded to the heuristic's length, node by node | 18.5 vs 18.5 | +0.050 | +0.039 | +0.020 | -0.002 | -0.018 |
| heuristic's lists cut or padded to simple's length, node by node | 21.2 vs 21.2 | +0.036 | +0.016 | +0.004 | -0.012 | -0.020 |
| rebuilt: simple M = 14 vs heuristic M = 16 | 18.4 vs 18.5 | +0.019 | +0.005 | -0.018 | -0.033 | -0.034 |
| rebuilt: simple M = 16 vs heuristic M = 20 | 21.2 vs 21.6 | +0.013 | -0.014 | -0.029 | -0.041 | -0.036 |

**List length is part of the answer, not all of it.** At ef_search 10 simple stays ahead in all
four. Shortening simple's lists changes almost nothing; lengthening the heuristic's closes about a
third of the gap; rebuilding with another M closes most of it, but M also changes the layers and the
build searches, so that is not a pure test of length. Extra work is not the reason either: at equal
ef_search simple computes *fewer* distances (407 vs 424 at 10). What explains the rest is open. In
practice, the lead is where recall is too low to be useful (0.41-0.70).

**Predictions** (written before the code):

| # | Prediction | Result | Verdict |
|---:|---|---|---|
| 1 | Clustered 10K: simple leaves nodes unreachable on layer 0, the heuristic none | 39 vs 0 | right |
| 2 | Heuristic has higher recall on clustered data, most at small ef_search | +0.162 at 10, +0.034 at 160 | right |
| 3 | On random data the gap is small | -0.051 at 10 to +0.015 at 160: smaller, but simple wins up to 40 | partly right |
| 4 | Heuristic lists are shorter, so each expansion is cheaper | shorter (14.1 vs 24.8), but not cheaper: 290 vs 206 distances per query at ef_search 40 | half wrong |
| 5 | Pure-Python HNSW is slower than brute force at 10K | 2.3x slower at ef_search 10, 3.0x at 20 | right |

The lesson also gave the wrong main cause for prediction 2: unreachable islands. Result 3 shows it
is walks that start in the wrong cluster and stop there.

**What it shows.**
- On clustered data the heuristic is clearly better: recall@10 0.991 in 0.50 ms, against 0.966 in
  1.51 ms for simple. It is the default. The price is a 17-30% longer build at 10K.
- Shorter lists do not mean less work. Simple's neighbours mostly know each other, so many are
  already visited; the heuristic's links lead to new nodes, and each one must be scored.
- High recall can hide lost vectors. On random 10K the heuristic makes 43 vectors (0.43%)
  impossible to find with any ef_search, yet none was a true top-10 neighbour of a query.

- The heuristic is not better everywhere: on random data simple wins up to ef_search 40.

**Limits.** **One seed**: one dataset, one set of levels and one build per rule, so differences of a
few thousandths, and the exact numbers of missed nodes, could change with another seed. One timing
pass per setting, so small time differences mean little. 10K vectors at most: pure-Python builds
cost 1.5-2.6 ms per insertion. Synthetic clusters are cleaner than real embeddings (step 30).

## E7. HNSW parameter sweep: M x ef_construction x ef_search at 1K, 10K and 100K (step 18)

**Question.** (1) How do recall@10 and speed trade off as ef_search grows, for M = 8, 16 and 32?
(2) Which setting is fastest for a target recall, against brute force and IVF? (3) What do M and
ef_construction cost in build time and memory, and what do they buy? (4) With a huge ef_search, is
every neighbour found unless it is unreachable?

**Setup.** The data of E3-E6: `make_clustered` (100 clusters, spread 0.5) and `make_random` at 1K,
10K and 100K; 128-D, seed 0, 1,000 queries, L2, k = 10. Clustered: M = 8, 16, 32 at ef_construction
100, and ef_construction 50 and 200 at M = 16. Random (a control): the default build only (M = 16,
ef_construction 100). ef_search 10, 20, 50, 100, 200, 400. BLAS 1 thread, browsers closed, queries
timed with nothing else running. IVF's numbers are E5's; brute force and one IVF setting (256/4)
were measured again at 100K: single-query times agree with E5 within 1% and 6%.

**Commands.** `python benchmarks/bench_hnsw.py` (23 min) → `results/hnsw.csv`,
`results/hnsw_builds.csv`, `plots/hnsw_sweep.png`, `plots/hnsw_vs_ivf.png`, `plots/hnsw_build.png`.
The 10K part was measured again with `--only 10000` (see Measurement noise). Stuck queries
(untimed, 6 min): `--investigate` → `results/hnsw_stuck.csv`.

**Result 1: recall and speed against ef_search, clustered 100K** (ef_construction 100; recall@10,
ms per query, speedup over brute force's 2.76 ms, one query at a time):

| ef_search | M = 8 | ms | speedup | M = 16 | ms | speedup | M = 32 | ms | speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.447 | 0.53 | 5.2x | 0.658 | 0.50 | 5.6x | **0.760** | 0.49 | 5.6x |
| 20 | 0.614 | 0.70 | 4.0x | 0.818 | 0.67 | 4.1x | **0.902** | 0.67 | 4.2x |
| 50 | 0.830 | 1.15 | 2.4x | 0.957 | 1.13 | 2.5x | **0.989** | 1.16 | 2.4x |
| 100 | 0.931 | 1.86 | 1.5x | 0.992 | 1.82 | 1.5x | **0.999** | 1.80 | 1.5x |
| 200 | 0.977 | 3.04 | 0.9x | 0.998 | 2.84 | 1.0x | 1.000 | 2.66 | 1.0x |
| 400 | 0.993 | 4.57 | 0.6x | 1.000 | 3.95 | 0.7x | 1.000 | 3.66 | 0.8x |

![HNSW recall against ef_search and speed](benchmarks/plots/hnsw_sweep.png)

The default build in full, clustered 100K ("distances" = vectors scored per query, of 100,000):

| ef_search | recall@10 | distances | mean ms | p95 ms | QPS | speedup | batched QPS | batched speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.658 | 332 | 0.50 | 0.57 | 2,017 | 5.6x | 2,063 | 1.56x |
| 20 | 0.818 | 465 | 0.67 | 0.74 | 1,500 | 4.1x | 1,540 | 1.17x |
| 50 | 0.957 | 726 | 1.13 | 1.21 | 888 | 2.5x | 897 | 0.68x |
| 100 | 0.992 | 932 | 1.82 | 2.01 | 548 | 1.5x | 555 | 0.42x |
| 200 | 0.998 | 1,072 | 2.84 | 3.11 | 352 | 1.0x | 354 | 0.27x |
| 400 | 1.000 | 1,147 | 3.95 | 4.20 | 253 | 0.7x | 254 | 0.19x |

**Result 2: the fastest setting per target** (HNSW: M/ef_construction/ef_search; IVF: nlist/nprobe,
from E5; "batched" is each index's fastest batched setting, against batched brute force):

| Data | recall@10 >= | HNSW | one at a time | batched | IVF | one at a time | batched |
|---|---:|---|---:|---:|---|---:|---:|
| clustered 1K | 0.95 | 16/50/10 | 0.304 ms, 0.22x | 0.03x | 256/8 | 0.053 ms, 1.23x | 0.37x |
| clustered 10K | 0.95 | 32/100/20 | 0.490 ms, 0.35x | 0.15x | 64/1 | 0.058 ms, 2.85x | 2.35x |
| clustered 100K | 0.90 | 32/100/20 | 0.665 ms, 4.15x | 1.16x | 1024/8 | 0.218 ms, 12.63x | 5.40x |
| clustered 100K | 0.95 | 16/200/50 | 1.125 ms, 2.45x | 0.68x | 256/4 | 0.240 ms, 11.48x | 3.79x |
| clustered 100K | 0.99 | 32/100/100 | 1.797 ms, 1.54x | 0.42x | 256/4 | 0.240 ms, 11.48x | 3.79x |
| random 1K | 0.95 | 16/100/50 | 0.961 ms, 0.07x | 0.01x | 64/64 | 0.148 ms, 0.42x | 0.07x |
| random 10K | 0.95 | 16/100/200 | 3.498 ms, 0.05x | 0.02x | 64/64 | 0.577 ms, 0.30x | 0.15x |
| random 100K | 0.90 | not reached (best 0.818) | - | - | 64/64 | 12.92 ms, 0.21x | 0.06x |

![HNSW against IVF at 100K](benchmarks/plots/hnsw_vs_ivf.png)

**Result 3: what the build settings cost** (clustered; "unreached" = nodes a BFS from the entry
point misses on layer 0; the last column is their share of the queries' true top-10 neighbours):

| M | ef_c | build 1K, s | 10K, s | 100K, s | 100K alone, s (estimate) | graph, B/vector | total at 100K, MB | unreached at 100K | true neighbours |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 100 | 1.6 | 19.5 | 321 | 258 | 85 | 72.6 | 858 | 0.08% |
| 16 | 50 | 1.0 | 10.2 | 226 | 181 | 149 | 78.9 | 316 | 0.02% |
| **16** | **100** | 1.5 | 19.0 | 358 | 287 | 149 | 78.9 | 178 | 0.01% |
| 16 | 200 | 2.3 | 35.8 | 579 | 464 | 149 | 78.9 | 106 | 0.01% |
| 32 | 100 | 1.5 | 18.7 | 338 | 271 | 276 | 91.7 | 41 | 0.00% |

The 100K graphs were built four at a time, each on its own fast core. Inserting the same 1,000
vectors into the default graph took 1.25x longer with four running than alone; the estimate divides
by that. It turned out too high: E8 built the default graph alone in 206 s, not 287 s. Random 100K
took 575 s and left **2,201 nodes (2.2%) unreached**, which are 0.02% of the true neighbours. Brute
force stores 64.0 MB; IVF at 100K builds in 0.2-15 s.

![HNSW build time, memory and what ef_construction buys](benchmarks/plots/hnsw_build.png)

**Result 4 (the Check): ef_search = N.** Over all 18 graphs, 4 of 19,200 true neighbours were
missed, all with M = 8, and **none of the 4 was reachable** from the walk's starting node. So the
search is exact among what it can reach. Only 20 queries per graph were tested at 100K (each takes
long), and they missed nothing.

**Result 5: ef_construction matters once clusters are large.** recall@10 on clustered 100K, M = 16:

| ef_search | ef_construction 50 | 100 | 200 |
|---:|---:|---:|---:|
| 10 | 0.636 | 0.658 | 0.677 |
| 50 | 0.931 | 0.957 | 0.970 |
| 100 | 0.966 | 0.992 | 0.996 |
| 400 | **0.985** | 1.000 | 1.000 |

At 1K and 10K, going from 50 to 200 never gains more than 0.003. At 100K the cheap build cannot be
rescued by a larger ef_search: 0.985 at 400 and still 0.994 at 1,600.

**The cause is open.** The guess was that whole queries get stuck in a wrong cluster (E6, Result 3).
It is wrong: at ef_search 400 **no query is stuck** in any of the three graphs checked. Being stuck
does happen at ef_search 100: 13 queries with M = 8 and 2 with the default build, all of which
started in another cluster. Unreachable nodes explain only 0.02 of the 1.5 percentage points lost.
So the lost neighbours are in the right cluster and reachable, but the walk stops before it gets to
them.

**Predictions** (written before the code):

| # | Prediction | Result | Verdict |
|---:|---|---|---|
| 1 | Slower than brute force at 1K and 10K; 2-3x faster on clustered 100K at recall >= 0.95 | at best 0.22x and 0.46x; 2.45x | right |
| 2 | IVF stays faster than HNSW on clustered 100K | 0.240 ms at recall 1.000, against 1.80 ms at 0.999 | right |
| 3 | Random 100K does not reach recall 0.90 at ef_search 400 | 0.818 | right |
| 4 | Larger M: higher recall at equal ef_search, but M = 16 and 32 close at equal time | higher, but not close: at 0.67 ms, 0.902 against 0.818 | half wrong |
| 5 | ef_construction 50 → 200 more than doubles the build for a small gain in recall | 2.4-3.5x the build; gain up to 0.003 at 1K and 10K, but up to 0.041 at 100K | half wrong |
| 6 | Batched, the advantage at 100K mostly disappears | 1.16x at recall 0.90, 0.68x at 0.95 | right |
| 7 | Unreachable nodes at 100K cost less than 0.001 of recall@10 | at most 0.0008 (M = 8) | right |

**What it shows.**
- **The algorithm works; the implementation is the bottleneck.** With M = 32 and ef_search 100,
  HNSW scores 1,031 vectors instead of 100,000 (97x fewer) for recall 0.999, yet is only 1.54x
  faster: each distance costs 1.7 µs in Python against 0.028 µs in brute force's one BLAS call.
  Step 19 attacks this.
- **The crossover with brute force is at about 1,100 distances at 100K** (ef_search 200). The lesson
  estimated 1,300.
- **M = 32 beats M = 16 on this data at 100K**: more recall in the same time and build time, for 16%
  more memory. It scores 6-32% more vectors, which costs nothing visible while the Python overhead
  dominates. That may change after step 19.
- **Recall depends on the cluster size more than on N.** At ef_search 10 the default gives 0.943 on
  10K vectors in clusters of ~100 and 0.658 on 100K in clusters of ~1,000. E6 measured 0.697 on 10K
  vectors in clusters of ~1,000.
- **On clustered data IVF beats HNSW at every size and target.** Clean, separate clusters are its
  best case: one cell nearly equals one cluster. On random 100K the two are close to each other, and at recall
  0.70 and above both are slower than brute force.

**Measurement noise.** Something slowed the laptop during the 10K part of the first run: brute force
took 0.196-0.264 ms (E5: 0.165-0.171) and the default build 26.6 s (E6: 19.1 s). The 10K part was
run again alone: 0.165-0.169 ms and 19.0 s. Recall and distance counts were identical in both runs.
The tables use the second run for 10K and the first for 1K and 100K, where brute force agreed with
E5 before and after the HNSW timings.

**Limits.** One seed, one build per setting, synthetic data with clean clusters. M and
ef_construction were varied one at a time, so their combinations are untested, and M = 32 was not
tried on random data. Batched HNSW from ef_search 100 up was timed on 200 queries instead of 1,000.
The 100K build times are inflated by sharing, and the M = 8 build ran partly with fewer neighbours,
so compare them loosely.

## E8. HNSW compiled with Numba: before and after, and M = 16 against 32 again (step 19)

**Question.** (1) How much faster are building and searching when the inner loops run as machine
code? (2) Is it still the same graph, with the same answers? (3) How does HNSW now compare with
brute force and IVF? (4) E7 found M = 32 better than M = 16 at equal time, while Python overhead hid
the extra vectors it scores. Is it still better?

**Setup.** The data of E7: `make_clustered` (100 clusters, spread 0.5) and `make_random`, 128-D, seed
0, 1,000 queries, L2, k = 10, ef_construction 100. Python and compiled, M = 16, on clustered data;
compiled, M = 16 and 32, on both. BLAS 1 thread, laptop on mains, browsers closed, everything timed
on one performance core with nothing else running. The compiler's own time is not included.

**Command.** `python benchmarks/bench_hnsw_fast.py` (13 min) → `results/hnsw_fast.csv`,
`results/hnsw_fast_builds.csv`, `plots/hnsw_fast.png`, `plots/hnsw_fast_m.png`.

**Result 1: before and after** (clustered, M = 16; recall is the same in both versions):

| N | | recall@10 | Python | compiled | faster |
|---:|---|---:|---:|---:|---:|
| 1K | build | | 1.52 s | 0.035 s | 43x |
| 1K | one query, ef_search 50 | 1.000 | 0.83 ms | 0.028 ms | 30x |
| 1K | batched QPS, ef_search 50 | 1.000 | 1,219 | 67,450 | 55x |
| 10K | build | | 19.1 s | 0.47 s | 41x |
| 10K | one query, ef_search 50 | 1.000 | 0.81 ms | 0.028 ms | 29x |
| 10K | batched QPS, ef_search 50 | 1.000 | 1,248 | 69,443 | 56x |
| 100K | build | | 206 s | 8.1 s | 25x |
| 100K | one query, ef_search 50 | 0.957 | 1.08 ms | 0.076 ms | 14x |
| 100K | batched QPS, ef_search 50 | 0.957 | 942 | 16,256 | 17x |

Clustered 100K in full ("speedup" = over brute force's 2.73 ms one at a time, 1,312 QPS batched):

| ef_search | recall@10 | Python ms | compiled ms | p95 ms | faster | speedup | batched QPS | batched speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.658 | 0.480 | 0.035 | 0.042 | 13.7x | 77.8x | 46,417 | 35.4x |
| 20 | 0.818 | 0.639 | 0.047 | 0.054 | 13.7x | 58.5x | 29,782 | 22.7x |
| 50 | 0.957 | 1.077 | 0.076 | 0.090 | 14.2x | 36.1x | 16,256 | 12.4x |
| 100 | 0.992 | 1.736 | 0.111 | 0.139 | 15.6x | 24.5x | 10,455 | 8.0x |
| 200 | 0.998 | 2.710 | 0.166 | 0.220 | 16.3x | 16.4x | 6,674 | 5.1x |
| 400 | 1.000 | 3.790 | 0.260 | 0.354 | 14.6x | 10.5x | 4,180 | 3.2x |

![HNSW before and after compiling](benchmarks/plots/hnsw_fast.png)

- **One query at a time carries a fixed cost of about 12-14 µs** (at small ef_search) in the Python
  part of `search` (checking the input, translating ids). A batch pays it once. At 1K and ef_search 10
  it is three quarters of the 16 µs.
- **Why less is gained at 100K than at 10K** (batched, ef_search 50: 17x against 56x). Time per scored
  vector moves in opposite directions: Python 2.53 → 1.46 µs, compiled 0.045 → 0.085 µs. At 100K each
  expanded node brings about 12 new vectors instead of 6, so Python spreads the fixed cost of a NumPy
  call over more of them. The compiled code has no such cost, but 100K vectors take 51 MB, more than the
  18 MB L3 cache, while 10K take 5 MB. Waiting for memory is the likely reason it slows down; it was not
  measured.

**Result 2: the graph.** Every neighbour list of the two versions compared (clustered, M = 16):

| N | lists | other links | same links, other order | searches with other ids (of 6,000) |
|---:|---:|---:|---:|---:|
| 1K | 1,063 | 0 | 0 | 0 |
| 10K | 10,675 | 0 | 1 | 0 |
| 100K | 106,663 | 26 | 11 | 1 |

The algorithm is the same; the last digit of a distance is not, because the compiled loop adds the
products in another order. When two candidates are almost equally far, that can swap them: 0.03% of
the lists at 100K. Against E7's files, which also cover random data and M = 32, recall@10 differs by at
most 0.0003, the vectors scored per query by at most 0.16, and the unreachable nodes by 1 (2,200
instead of 2,201 on random 100K).

**Result 3: the fastest setting per target** (HNSW: M/ef_construction/ef_search, compiled; IVF:
nlist/nprobe, from E5; "batched" is each index's fastest batched setting):

| Data | recall@10 >= | HNSW | one at a time | batched | IVF | one at a time | batched |
|---|---:|---|---:|---:|---|---:|---:|
| clustered 1K | 0.95 | 16/100/10 | 0.016 ms, 4.1x | 2.1x | 256/8 | 0.053 ms, 1.2x | 0.4x |
| clustered 10K | 0.95 | 16/100/20 | 0.022 ms, 8.0x | 8.4x | 64/1 | 0.058 ms, 2.9x | 2.4x |
| clustered 100K | 0.90 | 32/100/20 | 0.056 ms, 48.5x | 18.2x | 1024/8 | 0.218 ms, 12.6x | 5.4x |
| clustered 100K | 0.95 | 16/100/50 | 0.076 ms, 36.1x | 12.4x | 256/4 | 0.240 ms, 11.5x | 3.8x |
| clustered 100K | 0.99 | 16/100/100 | 0.111 ms, 24.5x | 8.0x | 256/4 | 0.240 ms, 11.5x | 3.8x |
| random 10K | 0.95 | 32/100/100 | 0.115 ms, 1.5x | 0.8x | 64/64 | 0.577 ms, 0.3x | 0.2x |
| random 100K | 0.90 | 32/100/400 | 1.296 ms, 2.1x | 0.6x | 64/64 | 12.92 ms, 0.2x | 0.1x |
| random 100K | 0.95 | not reached (best 0.939) | - | - | 64/64 | 12.92 ms, 0.2x | 0.1x |

IVF 256/4 measured again in this run: 0.246 ms at recall 0.9999.

**Result 4: M = 16 against 32, compiled.** "M = 16 in the same time" is read off M = 16's curve at the
time M = 32 needed:

| Data | ef_search | recall, M = 16 | M = 32 | ms, M = 16 | M = 32 | M = 16 in the same time |
|---|---:|---:|---:|---:|---:|---:|
| clustered 10K | 10 | 0.943 | 0.949 | 0.019 | 0.020 | **0.953** |
| clustered 10K | 20 | 0.991 | 0.993 | 0.022 | 0.023 | 0.992 |
| clustered 100K | 10 | 0.658 | **0.760** | 0.035 | 0.041 | 0.739 |
| clustered 100K | 20 | 0.818 | **0.902** | 0.047 | 0.056 | 0.864 |
| clustered 100K | 50 | 0.957 | **0.989** | 0.076 | 0.086 | 0.967 |
| clustered 100K | 100 | 0.992 | **0.999** | 0.111 | 0.120 | 0.993 |
| random 100K | 10 | 0.155 | 0.231 | 0.036 | 0.058 | **0.264** |
| random 100K | 50 | 0.402 | **0.559** | 0.097 | 0.164 | 0.534 |
| random 100K | 200 | 0.696 | **0.860** | 0.354 | 0.629 | 0.774 |

![M = 16 against 32](benchmarks/plots/hnsw_fast_m.png)

M = 32 now does take longer at the same ef_search (it did not in E7), so its lead shrinks, but on
clustered 100K it does not disappear. On random 100K it leads only above a recall of about 0.5, and on
the smaller clustered sets the two are equal within 0.005.

**Why M = 32 keeps a lead:** time is not proportional to the vectors scored. Work per query on clustered
100K, counted once on 400 queries, starting from M = 16 at ef_search 50:

| Change | vectors scored | nodes expanded | time | recall@10 |
|---|---:|---:|---:|---:|
| ef_search 50 → 100 | 1.29x | **1.83x** | 1.47x | 0.957 → 0.992 |
| M = 16 → 32 | 1.19x | 0.97x | 1.14x | 0.957 → 0.989 |

A larger ef_search expands many more nodes, and most neighbours of those have been visited already: at
ef_search 100 the walk reads 2,399 links to find 940 new vectors. M = 32 finds more new vectors per
expanded node.

**Choices inside the compiled walk** (one-off measurements on clustered 100K, on battery, so compare
only within a row; the scripts were not kept):

| | with | without |
|---|---:|---:|
| one sorted array instead of two heaps, ef_search 10 | 30 µs | 50 µs |
| the same, ef_search 50 | 126 µs | 204 µs |
| the same, ef_search 400 | 587 µs | 629 µs |
| SIMD (allowing the sum to be reordered), one distance | 18 ns | 90-116 ns |

**Predictions** (written before the code, for clustered 100K):

| # | Prediction | Result | Verdict |
|---:|---|---|---|
| 1 | Same links at 1K and 10K; under 0.1% of the lists differ at 100K | 0, 0 and 0.03% | right |
| 2 | A query at ef_search 50 drops from 1.1 ms to about 0.1 ms | 1.08 → 0.076 ms | right |
| 3 | The build drops from about 290 s to about 30 s | 206 → 8.1 s | wrong: both numbers were too high |
| 4 | HNSW beats IVF's 0.24 ms at recall 0.95 | 0.076 ms | right |
| 5 | M = 32's lead almost disappears: in its 0.086 ms at ef_search 50, M = 16 reaches about 0.98 | 0.967 against 0.989 | wrong: it assumed time follows the vectors scored |

**What it shows.**
- **E7's diagnosis was right:** the algorithm was fine and Python was the bottleneck. The same walk over
  the same graph is 14-38x faster per query and 16-73x faster in batches.
- **On clustered 100K, HNSW is now the fastest index** up to recall 0.99: 3.2x faster than IVF at
  0.95 and 2.2x at 0.99. **Near recall 1.000 they are about equal**: HNSW needs 0.180 ms for 0.9997 and
  0.281 ms for 1.0000 (M = 32), IVF 0.246 ms for 0.9999. The comparison favours HNSW a little: IVF's
  loop is still NumPy.
- **On random data brute force still wins** for batches and for recall 0.95 and above at 100K.
- **M stays 16 by default.** It has the fastest setting for recall 0.95 and 0.99 on every clustered size
  and uses 79.3 MB instead of 92.1 MB. M = 32 is worth it when clusters are large and memory is not
  scarce. Step 30 repeats this on real embeddings.

**Two runs were thrown away.** The first ran with 16 BLAS threads although its header said 1: the
script imported NumPy before it set the limit. It showed as brute force taking 0.244 ms on clustered
10K but 0.135 ms on random, and as IVF 1024/8 having recall 0.922 instead of 0.926 with the same seed.
E1-E7 set the limit first and are not affected. In the second a browser was open, and brute force on
clustered 100K took 3.26 ms instead of 2.75. In the run reported here, brute force agrees with E7 within
7% and the Python version is 2-6% faster than in E7. The compiled code uses no BLAS, and its times
agree with those of the first run within 10%.

**Limits.** One seed, one build per setting, synthetic data with clean clusters, one laptop. The two
versions were compared list by list on clustered data with M = 16 only.

## E9. Saving and loading: files read into memory or mapped (step 20)

**Question.** How long do saving and loading take, and how big are the files, compared with building
the index again? What do the first queries cost after each kind of load, when the files are not in
memory yet (cold) and when they are (warm)? What does the first `add` after a load cost?

**Predictions for 100K** (written before this run):

1. Loading HNSW into memory is at least 50 times faster than building it again.
2. The files are smaller than the index in memory, because the id lookup table is made again instead
   of being saved: about 52 MB for brute force and 67 MB for HNSW.
3. For brute force, mapping the files gains nothing once the first query has run.
4. For HNSW with cold files, mapping loses from the first query on. *Corrected:* it first said that
   mapping wins for the first few queries, which contradicted the test it was based on: 3 ms to load
   + 85 ms for the first query is 88 ms, against 75 ms for reading everything into memory.

Only prediction 3 is blind. 1, 2 and 4 were informed by that test, one run on a 100K HNSW index
before the code was written.

**Setup.** Clustered data, D = 128, seed 0, k = 10, one thread, default settings of each index (IVF:
sqrt(N) cells, nprobe 8; HNSW: M = 16, ef_construction = 100, ef_search = 50, compiled). Each index is
built once and saved 7 times over the same folder. Then it is loaded 7 times in each of four ways,
taking turns: cold or warm files, read into memory or mapped. Each load is followed by 100 different
queries, one at a time. Medians. Every answer was compared with the original index's: all identical.

- *Cold:* the system was told to forget the files, so they come from the disk (an NVMe SSD, ext4).
- *Warm:* the files are in the system's page cache, its copy of recently used files in memory.
- Both were checked by counting the bytes read from the disk: 52-66 MB per cold load at 100K, 0 per warm
  one.

**Command.** `python benchmarks/bench_persistence.py` (42 s) → `benchmarks/results/persistence.csv`,
`persistence_curves.csv`, `persistence_new_process.csv`, `benchmarks/plots/persistence.png`.

**Result 1: saving, loading and building again** (ms):

| index | N | build | save | of it, waiting for the disk | files, MB | in memory, MB | load into memory, cold | warm | load mapped, cold | warm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| brute force | 1,000 | 0.4 | 6.5 | 5.2 | 0.52 | 0.64 | 2.2 | 0.4 | 0.9 | 0.4 |
| brute force | 10,000 | 4.2 | 10.2 | 7.1 | 5.24 | 6.17 | 5.2 | 1.2 | 2.5 | 0.9 |
| brute force | 100,000 | 39.5 | 49.1 | 26.5 | 52.40 | 64.04 | 40.6 | 14.8 | 9.8 | 5.2 |
| IVF | 1,000 | 5.9 | 11.7 | 9.5 | 0.55 | 0.67 | 2.6 | 0.6 | 1.3 | 0.7 |
| IVF | 10,000 | 89.2 | 16.8 | 11.4 | 5.37 | 6.39 | 5.7 | 1.9 | 3.4 | 1.6 |
| IVF | 100,000 | 3,859 | 62.1 | 34.5 | 53.36 | 65.81 | 46.7 | 22.5 | 13.6 | 10.8 |
| HNSW | 1,000 | 37.0 | 15.3 | 11.6 | 0.67 | 0.79 | 2.5 | 0.8 | 1.5 | 0.9 |
| HNSW | 10,000 | 473 | 20.8 | 16.0 | 6.65 | 7.75 | 7.0 | 2.5 | 3.5 | 2.0 |
| HNSW | 100,000 | 9,033 | 73.0 | 42.7 | 66.45 | 79.30 | 61.5 | 29.3 | 27.5 | 14.2 |

At 100K, loading HNSW from the disk is 147x faster than building it, and IVF 83x. Brute force gains
nothing: building it only copies vectors that are already in memory. More than half of a save is waiting
for the disk to confirm the data, which is the price of surviving a power cut.

**Result 2: the first queries, 100K, cold files** (ms):

| index | loaded | load | query 1 | query 2 | queries 91-100 | load + 1 query | load + 100 |
|---|---|---:|---:|---:|---:|---:|---:|
| brute force | into memory | 40.6 | 3.12 | 2.88 | 2.77 | 44.1 | 320.8 |
| brute force | mapped | 9.8 | 29.53 | 3.51 | 2.75 | **39.3** | **314.7** |
| IVF | into memory | 46.7 | 0.56 | 0.46 | 0.36 | **47.3** | **83.5** |
| IVF | mapped | 13.6 | 44.98 | 3.02 | 0.35 | 59.0 | 102.1 |
| HNSW | into memory | 61.5 | 0.17 | 0.11 | 0.075 | **61.7** | **69.6** |
| HNSW | mapped | 27.5 | 52.10 | 13.91 | 0.093 | 79.7 | 121.3 |

**Result 3: the same with warm files** (ms):

| index | loaded | load | query 1 | query 2 | queries 91-100 | load + 1 query | load + 100 |
|---|---|---:|---:|---:|---:|---:|---:|
| brute force | into memory | 14.8 | 3.12 | 2.87 | 2.78 | 17.9 | 296.9 |
| brute force | mapped | 5.2 | 3.67 | 2.82 | 2.72 | **9.0** | **279.4** |
| IVF | into memory | 22.5 | 0.57 | 0.44 | 0.35 | 23.1 | 60.0 |
| IVF | mapped | 10.8 | 2.42 | 0.58 | 0.34 | **13.2** | **50.6** |
| HNSW | into memory | 29.3 | 0.18 | 0.11 | 0.077 | 29.5 | 37.2 |
| HNSW | mapped | 14.2 | 1.54 | 0.59 | 0.079 | **15.7** | **24.4** |

![Time since the load began, after each query](benchmarks/plots/persistence.png)

**Result 4: a program that has just started, and the first `add`** (100K, warm files, medians of three new
processes; memory is the program's own, which does not include mapped files):

| index | loaded | start Numba, ms | load | query 1 | own memory after it, MB | first add, ms | own memory it added, MB | second add, ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| brute force | into memory | - | 19.6 | 3.3 | 66.2 | 7.4 | 1.2 | 0.04 |
| brute force | mapped | - | 10.0 | 3.8 | 13.8 | 7.5 | 52.3 | 0.04 |
| IVF | into memory | - | 27.1 | 0.7 | 66.8 | 12.7 | 2.1 | 4.93 |
| IVF | mapped | - | 15.5 | 2.5 | 13.4 | 14.9 | 54.9 | 5.26 |
| HNSW | into memory | 74 | 33.5 | 82.8 | 98.1 | 12.1 | 28.4 | 0.27 |
| HNSW | mapped | 79 | 19.6 | 81.8 | 34.9 | 15.1 | 81.3 | 0.26 |

**Against the predictions.**

1. *Right.* HNSW: 147x with cold files, 308x with warm ones.
2. *Right.* 52.4 MB for brute force and 66.5 MB for HNSW, against 64.0 and 79.3 MB in memory. Almost all
   of the difference is the id lookup table.
3. *Wrong.* Mapped brute force stays ahead after the first query: by 4-6 ms with cold files and 9-17 ms
   with warm ones, of about 300 ms for 100 queries. Reading into memory copies all the vectors from the
   page cache to the program's own memory; mapping uses the page cache itself and never makes that copy.
4. *Right, as corrected.* Mapped HNSW is 18 ms behind after one query and 52 ms behind after 100.

**What it shows.**

- **Mapping moves the reading, it does not remove it.** Brute force reads its file from start to end,
  which the disk does as fast during a query as during a load. HNSW and IVF jump around in the file, and
  each jump to a page that is not in memory waits for the disk. After 100 queries the whole vector file
  had been read anyway, because the system also reads the neighbourhood of each page.
- **Cold files: read HNSW and IVF into memory. Warm files: mapping is faster for all three,** by 9-17 ms
  over 100 queries.
- **A mapped HNSW load still takes 27.5 ms from a cold disk,** not the 3 ms of the test before the code was
  written, because it now reads and checks the whole graph (15 MB with the ids and norms).
- **For a program that runs one HNSW query, Numba costs more than the index:** about 160 ms to import it and
  fetch the compiled code, against 20-34 ms for the load. A server pays that once.
- **The first add ends the memory saving.** It brought 52 MB of vectors into the memory of a mapped brute
  force index, and only 1 MB into that of a loaded one. For HNSW, the graph's arrays double as well (28 MB
  in both cases).

**Limits.** One disk, one seed, synthetic data. "Cold" means not in the system's memory; the SSD's own cache
cannot be cleared. The main reason to map files, an index larger than memory, was not measured: the
largest here is 66 MB. The later queries of a mapped brute force index were about 2% faster with warm
files; why was not investigated.

## E10. Deleting vectors: HNSW repair, compaction and insert speed (step 21)

**Question.** How do recall and query time change as vectors are deleted, before and after `compact()`,
and against an index built again from the vectors that are left? Does linking back in the repair of the
HNSW graph pay off? How fast are deletes, compaction and inserts?

**Predictions for 100K** (written before this run):

1. HNSW loses less than 1 point of recall@10 when 10% of the vectors are deleted at random.
2. At 40%, the repaired HNSW graph stays within 2 points of a rebuild.
3. Deleting saves brute force no time until `compact()`. With 40% deleted, a query then takes about 40%
   less time, which is about 1.67x faster.
4. `compact()` does not change HNSW's recall at all, because the graph is the same.

1 and 2 were informed by tests on 100K vectors with four seeds, made to choose the repair rule before it
was written. 3 and 4 are blind.

**Setup.** Clustered data (100 clusters), D = 128, seed 0, k = 10, 1,000 queries, one thread, default
settings of each index (IVF: sqrt(N) cells, nprobe 8; HNSW: M = 16, ef_construction = 100, ef_search = 50,
compiled). Each row starts from a copy of the same built index and deletes 0, 5, 10, 20 or 40% of it in one
call, with `auto_compact=False`. The index is then measured, compacted, measured again and compared with one
built from the vectors that are left. After every delete the exact answers are computed again from those
vectors.

- *Random:* any vectors. Every query keeps most of its neighbours.
- *Whole clusters:* 5, 10, 20 or 40 of the 100 clusters. Queries that belong to a deleted cluster lose all
  their near neighbours at once.
- *Unreachable:* live nodes that no walk along the links of layer 0 gets to from the entry point.

**Command.** `python benchmarks/bench_delete.py` (3 min 16 s) → `benchmarks/results/delete.csv`,
`delete_link_back.csv`, `delete_speed.csv`, `benchmarks/plots/delete.png`.

**Result 1: recall@10 at 100K.** `compact()` changed no recall in any row, so it has no column.

| deleted | IVF after `delete` | IVF built again | HNSW after `delete` | HNSW built again | unreachable nodes, HNSW after `delete` | built again |
|---|---:|---:|---:|---:|---:|---:|
| nothing | 1.0000 | | 0.9568 | | 178 | |
| 5% random | 1.0000 | 1.0000 | 0.9678 | 0.9636 | 168 | 165 |
| 10% random | 1.0000 | 1.0000 | 0.9702 | 0.9769 | 148 | 143 |
| 20% random | 1.0000 | 1.0000 | 0.9699 | 0.9759 | 141 | 122 |
| 40% random | 1.0000 | 1.0000 | 0.9851 | 0.9859 | 91 | 69 |
| 5 clusters | 0.9945 | 0.9930 | 0.9295 | 0.9347 | 172 | 169 |
| 10 clusters | 0.9869 | 0.9880 | 0.9051 | 0.8979 | 158 | 151 |
| 20 clusters | 0.9817 | 0.9769 | 0.8521 | 0.8582 | 136 | 130 |
| 40 clusters | 0.9706 | 0.9532 | 0.7462 | 0.7766 | 105 | 99 |

Brute force is exact in every row. At 10K, random deletes cost no recall at all, no node is unreachable, and
with 40 clusters gone HNSW has 0.967 (built again 0.966) and IVF 0.993 (0.990).

**Result 2: the queries whose own cluster is gone** (recall@10, 100K):

| clusters deleted | IVF after `delete` | IVF built again | HNSW after `delete` | HNSW built again |
|---:|---:|---:|---:|---:|
| 5 | 0.898 | 0.870 | 0.426 | 0.417 |
| 10 | 0.881 | 0.891 | 0.439 | 0.357 |
| 20 | 0.915 | 0.893 | 0.444 | 0.464 |
| 40 | 0.929 | 0.887 | 0.436 | 0.505 |

For all other queries IVF stays at 1.000 and HNSW at 0.958-0.967. A separate check with 40 clusters gone (not
part of the script) shows why these are hard: their 10 nearest neighbours lie in 2.5 clusters on average, and
in 1.0 for the other queries. A wider search helps: ef_search 50, 200 and 800 find 0.44, 0.73 and 0.96 of
them, at 0.08, 0.18 and 0.59 ms per query.

**Result 3: query time and memory, 100K, random deletes** (ms per query, one at a time; MB):

| deleted | brute force after `delete` | after `compact` | IVF after `delete` | after `compact` | HNSW after `delete` | after `compact` | HNSW memory after `delete` | after `compact` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 2.82 | | 0.349 | | 0.076 | | 79.3 | |
| 5% | 2.77 | 2.61 | 0.321 | 0.322 | 0.078 | 0.075 | 79.0 | 75.6 |
| 10% | 2.79 | 2.50 | 0.326 | 0.313 | 0.075 | 0.077 | 78.7 | 71.9 |
| 20% | 2.78 | 2.24 | 0.288 | 0.287 | 0.071 | 0.070 | 78.0 | 61.9 |
| 40% | 2.83 | 1.69 | 0.240 | 0.231 | 0.063 | 0.060 | 76.7 | 47.0 |

![Recall and query time as vectors are deleted](benchmarks/plots/delete.png)

**Result 4: linking back in HNSW's repair, 100K, four seeds** (mean recall@10, and unreachable nodes):

| deleted | not linking back | linking back | built again | unreachable: not linking back | linking back | built again |
|---|---:|---:|---:|---:|---:|---:|
| nothing | 0.9626 | 0.9626 | 0.9626 | 177-178 | 177-178 | 177-178 |
| 10% random | 0.9634 | **0.9716** | 0.9715 | 172-173 | 146-148 | 141-147 |
| 40% random | 0.9677 | **0.9849** | 0.9882 | 172-176 | 89-92 | 67-69 |
| 10 clusters | 0.8980 | **0.9043** | 0.8981 | 158-160 | 158-160 | 151-157 |
| 40 clusters | 0.7286 | **0.7509** | 0.7701 | 105-110 | 103-110 | 98-99 |

Linking back was better in all 16 comparisons (4 deletes x 4 seeds), by 0.5 to 3.4 points. The seeds change
HNSW's random levels; the data and the deleted vectors are the same.

**Result 5: speed at 100K** (ms per call, and vectors per second):

| | brute force | IVF | HNSW |
|---|---:|---:|---:|
| delete 1 | 0.05 | 5.3 | 8.8 |
| delete 100 in one call | 0.09 | 5.4 | 18.5 |
| delete 10,000 in one call | 3.2 (3.2 M/s) | 8.2 (1.2 M/s) | 677 (15 K/s) |
| `compact()` with 20% dead | 12 | 16 | 23 |
| insert one by one | 0.008 (126 K/s) | 5.8 (173/s) | 0.144 (6.9 K/s) |
| insert 1,000 at a time | 0.24 (4.1 M/s) | 6.9 (145 K/s) | 124 (8.1 K/s) |

**Against the predictions.**

1. *Right.* With 10% deleted at random, HNSW's recall rose by 1.3 points: a smaller index is easier to search.
2. *Right for random deletes, wrong for whole clusters.* At 40% the repaired graph is 0.1 points behind a
   rebuild after random deletes, but 3.0 points after deleting clusters (1.9 on average over four seeds).
3. *Right.* 2.82 ms with nothing deleted, 2.83 ms with 40% deleted, 1.69 ms after `compact()`: 40% less time,
   1.67x faster.
4. *Right,* in all 16 rows.

**What it shows.**

- Repairing is good enough to skip the rebuild after random deletes. After whole clusters are deleted most of
  the loss is not the repair's fault: a rebuilt HNSW loses nearly as much, because the remaining neighbours
  are harder to find.
- For HNSW and IVF, `compact()` is about memory (79 to 47 MB with 40% deleted), not speed: neither visits dead
  rows. For brute force it is about both.
- `compact()` takes 19-33 ms for HNSW at 100K, and building takes 9 s (E9).
- Delete in batches. HNSW must read every list to find the links to a dead node, and IVF sorts its lists
  again, whether 1 or 100 vectors go. For IVF the same holds for inserts.

**What the first run found.** It had the same data and settings, and led to three changes before this run:

- *IVF spent its probes on empty cells.* Deleted clusters leave cells without vectors, whose centroids are
  still the nearest ones. With 40 clusters gone recall was 0.836, and 84 of 1,000 queries got fewer than 10
  results although 60% of the vectors were left. Empty cells are now ranked last: 0.971, no short results.
  Those queries take longer (0.23 → 0.37 ms), because they now scan 8 cells with vectors in them.
- *Deleting one vector from HNSW took 30 ms.* The compiled code called a function for every list, although
  most have no link to a dead node. Checking first gives the same graphs in 8.8 ms.
- *"Built again" was timed about 7% too slow,* because its arrays came from another process and were not in
  large memory pages. They are now copied first.

HNSW's recall and the whole of Result 4 came out the same in both runs.

**Limits.** Results 1 to 3 use one seed, and differences of about half a point between seeds are normal
(Result 4), so the crossing lines in the plot mean "about equal". One synthetic dataset with well-separated
clusters. One delete from a full index, not many rounds of deletes and inserts. HNSW's `ef_search` is the
default; Result 2 shows that it matters most for queries far from any stored vector.

## E11. Filtering by metadata: inside the HNSW walk, after it, or by brute force (step 22)

**Question.** When only some vectors may be returned, how do recall and time change with the filter's
selectivity (the share of vectors that pass), for filtering inside the HNSW walk, filtering its results
afterwards (post-filtering), and brute force on what passes? Where should HNSW switch to brute force? What
does making the filter itself cost?

**Predictions** (written before any filtering code; "random" means that passing has nothing to do with where
a vector is):

1. A walk needs about 20 x ef / s distances to find ef vectors that pass at selectivity s, and brute force
   needs s x N. So with ef = 50 they take the same time at s = sqrt(20 x ef / N): **10% at 100K and 32% at
   10K**. Below that brute force is faster.
2. At 100K and 1% the walk is at least 10 times slower than brute force on the 1,000 vectors that pass.
3. With random filters, the walk's recall at 50% and 10% is at least as high as without a filter, because it
   looks at more of the graph.
4. Post-filtering that fetches more until it has k results is faster than the walk at 10%, because it stops
   as soon as it has k and not ef vectors that pass, and its recall is lower for the same reason.
5. When the filter excludes the query's own cluster, the walk loses at least 10 points of recall at 50%,
   compared with a random filter of the same selectivity.
6. IVF, scanning as many passing vectors as it scans without a filter, keeps a recall at least as high as
   without one at every selectivity, and takes at most twice as long.
7. For HNSW at 100K, a filter used once costs more to make (SQLite, then the mask) than the search it is for,
   at every selectivity from 0.1% up.

1, 2 and 7 were informed by a test of SQLite and of brute force on 100K vectors (1%: 0.23 ms for the query,
0.26 ms for the mask, 0.04 ms to score what passes). No filtered walk had been timed. 3 to 6 are blind.

**Setup.** Clustered data (100 clusters), D = 128, seed 0, k = 10, 300 queries one at a time, one thread,
default settings (HNSW: ef_search 50; IVF: nprobe 8). The true answers come from an index that holds only
the vectors that pass.

- *Filtered walk:* HNSW with its switch to brute force turned off. *HNSW, as it is:* with the switch.
- *Post-filtering:* a normal HNSW search, filtered afterwards, with every advantage: it is compiled, it is
  told the selectivity s, it fetches max(50, k / s) results at first and then doubles until k of them pass.
- *Random filters:* passing has nothing to do with where a vector is. *Cluster filters:* only 50, 10 or 1 of
  the 100 clusters pass, so many queries lie in a cluster that does not.
- Making the filter is not part of the search times. Result 4 has it, and the total.

**Command.** `python benchmarks/bench_filter.py` (about 100 s; only Result 4: `--cost`, 41 s) →
`benchmarks/results/filter.csv`, `filter_cost.csv`, `filter_tradeoff.csv`, `benchmarks/plots/filter.png`.

**Result 1: random filters, 100K** (recall@10 and ms per query):

| pass | filtered walk | brute force on what passes | HNSW, as it is | post-filtering | IVF |
|---:|---:|---:|---:|---:|---:|
| no filter | | | 0.951, 0.08 | | 1.000, 0.36 |
| 100% | 0.951, 0.10 | 1.000, 2.86 | 0.951, 0.10 | 0.951, 0.07 | 1.000, 0.42 |
| 50% | 0.986, 0.14 | 1.000, 3.27 | 0.986, 0.14 | 0.938, 0.07 | 1.000, 0.38 |
| 10% | 0.999, 0.27 | 1.000, 0.94 | 0.999, 0.27 | 0.986, 0.15 | 1.000, 0.34 |
| 1% | 0.996, 3.86 | 1.000, 0.12 | 1.000, 0.13 | 0.986, 1.36 | 1.000, 0.13 |
| 0.1% | 1.000, 22.3 | 1.000, 0.03 | 1.000, 0.03 | 0.989, 14.9 | 1.000, 0.03 |

At 10K every recall is at least 0.994. No method returned fewer than 10 results in any row, at either size.

![Time and recall by selectivity, and the cost of a filter](benchmarks/plots/filter.png)

**Result 2: where the walk and brute force take the same time**

| N | predicted | measured, this run | first run | c in m^2 = c x ef x N | the switch in the code (c = 6) |
|---:|---:|---:|---:|---:|---:|
| 10K | 32% | 16.3% | 16.5% | 5.3 and 5.5 | 17.3% |
| 100K | 10% | 5.4% | 5.6% | 5.8 and 6.4 | 5.5% |

The prediction means c = 20. Counting the distances (a separate check, not part of the script) shows two
errors in it that partly cancel:

- *The walk meets far fewer nodes than 20 x ef / s.* At 100K and 10% it computes 1,105 distances, not 10,000.
  The query's own cluster has 1,000 vectors, so 100 of them pass, and that is enough for ef = 50. Around 5%
  this stops: 1,720 distances at 5%, 5,289 at 3%, 17,157 at 1%.
- *At 100K each of them costs more.* At 5% the walk takes 0.25 us per distance and brute force 0.07 us. At 10K
  both take about 0.08 us.

So it is partly luck that one constant fits both sizes. It has to be measured again on real data.

**Result 3: cluster filters, 100K** (recall@10 and ms, only the queries whose own cluster does not pass):

| clusters that pass | filtered walk | brute force on what passes | HNSW, as it is | post-filtering | IVF |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.708, 0.53 | 1.000, 3.30 | 0.708, 0.56 | 0.905, 1.73 | 0.929, 0.39 |
| 10 | 0.752, 1.63 | 1.000, 0.93 | 0.752, 1.59 | 0.822, 4.10 | 0.976, 0.32 |
| 1 | 0.895, 8.82 | 1.000, 0.11 | 1.000, 0.12 | 0.872, 26.4 | 1.000, 0.12 |

Queries whose own cluster passes are easy: 0.96 or more for HNSW and 1.000 for IVF. At 10K the walk's recall
stays at 0.97 or more for the others too.

**Result 4: what the filter costs, 100K** (ms; one condition on one key, HNSW through the engine; the same 300
queries as in Result 1, each asked once, mean):

| pass | SQLite | mask | mask for IVF | used once: filter + search | the same filter again: search only | the index without the engine |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 23.2 | 0.59 | 0.88 | 24.2 | 0.118 | 0.104 |
| 50% | 11.5 | 0.45 | 1.10 | 12.3 | 0.156 | 0.142 |
| 10% | 2.30 | 0.47 | 0.77 | 3.13 | 0.284 | 0.271 |
| 1% | 0.24 | 0.30 | 0.41 | 0.73 | 0.142 | 0.135 |
| 0.1% | 0.03 | 0.30 | 0.40 | 0.39 | 0.042 | 0.030 |

The engine adds about 0.01 ms to a search: it looks up the kept filter and makes the list of hits. Storing the
metadata of 100K vectors with one key each takes 0.23 s and 5.3 MB.

> **A mistake that was corrected here.** This part first asked one query 100 times in a row and took the median.
> That gave 0.15 ms at 10% and 0.065 ms at 50%, about half of the walk's time in Result 1, although the engine
> runs that same walk. A separate check at 10%: the query takes 0.27 ms when it is asked once among the 300, and
> 0.14 ms when it is repeated, with the same 1,073 distances both times. What it reads (about 0.7 MB) is then
> still in the processor's cache. Real queries differ, so the larger number is the honest one.

**Result 5: the walk and post-filtering with the same knob, 100K.** Both collect the same number of vectors
that pass before the best 10 are returned (recall@10 and ms; for cluster filters only the queries whose own
cluster does not pass):

| filter | method | 10 | 20 | 50 | 100 | 200 |
|---|---|---:|---:|---:|---:|---:|
| 50% random | walk | 0.776, 0.06 | 0.914, 0.09 | 0.986, 0.14 | 0.999, 0.20 | 1.000, 0.27 |
| | post-filtering | 0.938, 0.07 | 0.940, 0.07 | 0.990, 0.15 | 1.000, 0.23 | 1.000, 0.41 |
| 10% random | walk | 0.974, 0.13 | 0.998, 0.18 | 0.999, 0.27 | 0.999, 0.39 | 0.999, 1.11 |
| | post-filtering | 0.986, 0.14 | 0.998, 0.23 | 0.999, 0.50 | 0.999, 1.20 | 0.999, 3.02 |
| 50 clusters | walk | 0.378, 0.42 | 0.511, 0.44 | 0.708, 0.52 | 0.842, 0.64 | 0.918, 0.83 |
| | post-filtering | 0.905, 1.66 | 0.905, 1.66 | 0.926, 1.80 | 0.950, 1.88 | 0.970, 2.12 |
| 10 clusters | walk | 0.411, 1.20 | 0.558, 1.34 | 0.752, 1.58 | 0.869, 1.93 | 0.939, 2.49 |
| | post-filtering | 0.822, 3.99 | 0.849, 4.13 | 0.910, 4.96 | 0.947, 5.92 | 0.976, 7.68 |

**Against the predictions.**

1. *Wrong by a factor of 2.* 16% instead of 32%, and 5.4% instead of 10%. The shape was right: both are about
   3 times lower at 10 times the size.
2. *Right.* 32 times slower (3.86 against 0.12 ms).
3. *Right at 100K:* 0.986 and 0.999, against 0.951 without a filter. At 10K there is nothing to gain: 1.0000
   and 0.9993, against 1.0000.
4. *Right.* 0.15 against 0.27 ms, and 0.986 against 0.999. But that compares two settings, not two methods:
   at the same recall of 0.998 the walk is faster (0.18 against 0.23 ms, Result 5).
5. *Right at 100K,* by 28 points (0.708 against 0.986). *Wrong at 10K:* 3 points.
6. *Right for random filters:* 1.000 everywhere, at most 1.2 times the time. *Wrong for cluster filters:* 0.929
   with 50 clusters and 0.976 with 10, for the queries whose own cluster does not pass.
7. *Right.* Making the filter takes 4 times as long as the search at 1%, and 200 times at 100%.

**What it shows.**

- With random filters HNSW needs no special care: recall is never lower than without a filter, and the slowest
  point, around the switch, is about 0.4 ms. Without the switch, 0.1% would take 22 ms instead of 0.03.
- **HNSW's weak spot is a filter that leaves out the region the query is in.** The first ef vectors that pass
  are then not the nearest ones. The switch does not notice, because it only counts how many pass: with 10
  clusters brute force would be exact in 0.93 ms, and the walk takes 1.6 ms for a recall of 0.75. A larger
  `ef_search` helps (Result 5). IVF is the better choice for such filters.
- Post-filtering is not a bad method when half of the vectors pass: with random filters the two are about
  equal there. It falls behind when few pass or the filter leaves out the query's region, where the walk
  reaches the same recall in about half the time. It also has to know the selectivity.
- For a filter used once, finding the ids in SQLite is most of the time from 10% up, and the search hardly
  matters. That is why the engine keeps the last filters.

**The runs.** The first full run led to one change, the constant of the switch (4.5 → 6), and Result 5 was
added after it. All recalls of the other results are identical in both runs; the times differ by 2% in the
median, and by up to 24% in single rows. Result 4 was measured again on its own after the correction, with a
browser open but idle. Its last column repeats rows of Result 1, and at 100K the times agree within 6%.

**Limits.** One seed and one synthetic dataset, whose clusters are well separated. That affects Result 2 (the
size of a cluster sets how far the walk must go) and makes Result 3 harder than real text may be. Filters have
one condition. With 10 clusters only 24 of the 300 queries lie in a cluster that passes.

## E12. Searching with several threads (step 23)

**Question.** How many more queries per second do 2, 4 and 8 threads answer, for each index? What happens to the
time of a single query meanwhile? How much faster does k-means get when its assignment step is split? Do our
threads or OpenBLAS's own threads serve brute force better, and what if both are on?

**Predictions** (written before any threading code; a batch of 1,000 queries at 100K, against 1 thread):

1. HNSW answers at least 3.5 times as many queries with 4 threads, and 4 to 5 times as many with 8.
2. Brute force gains 2 to 3 times with 4 threads and at most 3.5 times with 8, because every thread has to read
   all the vectors from memory.
3. IVF gains at most 2 times with 4 threads and no more with 8: its loop over the queries is Python, which only
   one thread can run at a time.
4. Ids and distances are the same, bit for bit, for every number of threads.
5. No single query gets faster. With 8 threads searching at once, one query takes at least 1.5 times as long as
   when it is alone, for every index.
6. Amdahl's law, with the share that cannot be split measured on 1 thread, predicts the k-means time within 20%
   at 4 threads. At 8 it promises at least 25% too much: it assumes that all cores are equal, and this
   processor has 4 fast ones.
7. Building IVF gets at most 2 times faster with 4 threads, because choosing the first centroids is not split.
8. For brute force our threads are at least as fast as the same number of OpenBLAS threads, since they also
   split the top-k. Both at once (4 x 4) is slower than ours alone.

1 and 2 were informed by a small test on this laptop: 8 equal jobs in compiled code without the GIL ran 4.0
times faster with 4 threads and 4.7 times with 8, and 8 matrix multiplies 2.8 and 3.3 times. 3 to 8 are blind.

**Setup.** Clustered data (100 clusters), 10K and 100K x 128, seed 0, l2, k = 10, 1,000 queries, every index with its default settings,
OpenBLAS with 1 thread except in Result 4. This processor has 4 fast and 8 slow cores. "Own cores" means that t threads may use one
logical CPU of each of the t fastest cores, so 8 threads get 4 fast and 4 slow ones. "All CPUs" leaves the choice to the operating
system. "Cores alone" is a compiled loop that needs no memory: the most that t threads can gain on these cores. Medians of 5 runs that take turns.

**Command.** `python benchmarks/bench_threads.py` (184 s) → `benchmarks/results/threads.csv`, `threads_latency.csv`,
`threads_build.csv`, `threads_blas.csv`, `benchmarks/plots/threads.png`.

**Result 1: one batch of 1,000 queries,** queries per second (against 1 thread):

| N | index | 1 thread | 2 threads | 4 threads | 8 threads |
|---:|---|---:|---:|---:|---:|
| 10,000 | brute force | 14,750 | 27,639 (1.87x) | 48,576 (3.29x) | 54,218 (3.68x) |
| 10,000 | IVF | 8,161 | 12,416 (1.52x) | 13,746 (1.68x) | 2,410 (**0.30x**) |
| 10,000 | HNSW | 34,559 | 67,133 (1.94x) | 118,772 (3.44x) | 154,568 (4.47x) |
| 100,000 | brute force | 1,324 | 2,424 (1.83x) | 3,893 (2.94x) | 4,473 (3.38x) |
| 100,000 | IVF | 3,112 | 5,753 (1.85x) | 8,407 (2.70x) | 1,281 (**0.41x**) |
| 100,000 | HNSW | 10,060 | 18,977 (1.89x) | 34,806 (3.46x) | 37,773 (3.75x) |
| | cores alone | | (1.98x) | (3.90x) | (5.50x) |

That is with own cores. If the operating system places the threads, 4 threads gain less: 2.74x, 2.30x and 2.54x at 100K.

**Result 2: single queries, while all threads search,** N = 100,000: mean ms per query / queries per second of all threads together.

| index | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| brute force | 2.82 / 354 | 3.22 / 621 | 4.02 / 996 | 17.7 / 448 |
| IVF | 0.351 / 2,843 | 0.389 / 5,124 | 0.641 / 6,226 | 7.54 / 1,059 |
| HNSW | 0.119 / 8,384 | 0.120 / 16,637 | 0.133 / 29,825 | 1.87 / 4,260 |

**Result 3: building IVF,** N = 100,000, seconds. Only the assignment is split.

| threads | seeding | assignment | update | rest | total | Amdahl, equal cores | with the real cores |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.142 | 1.103 | 0.201 | 0.055 | 3.500 | 3.500 | 3.500 |
| 2 | 2.144 | 0.579 | 0.205 | 0.054 | 2.981 | 2.948 | 2.954 |
| 4 | 2.146 | 0.378 | 0.227 | 0.058 | 2.808 | 2.672 | 2.680 |
| 8 | 2.136 | 0.408 | 0.290 | 0.058 | 2.891 | 2.535 | 2.597 |

**Result 4: whose threads?** Brute force, N = 100,000, queries per second. For OpenBLAS alone it is the best of three chunk sizes
(32, 128 and 1,000 queries).

| threads | ours | OpenBLAS's | both |
|---:|---:|---:|---:|
| 2 | 2,424 | 1,728 | 1,642 |
| 4 | 3,893 | 1,684 | 2,229 |
| 8 | 4,473 | 1,179 | 2,214 |

On one thread, chunks of 32 and 128 queries are equally fast (1,322 and 1,281 queries per second). All 1,000 in one chunk: 207.

**Against the predictions.**

1. *Just missed.* 3.46x with 4 threads and 3.75x with 8 at 100K. At 10K it is 3.44x and 4.47x.
2. *Right.* 2.94x and 3.38x.
3. *Wrong.* 2.70x with 4 threads at 100K, so Python's share is smaller than I thought. And 8 threads are not just "no better": they are 2.4 times
   *slower* than one.
4. *Right.* The script compares every answer with that of one thread, bit for bit, and so do the tests.
5. *Right, but far too low.* With 8 threads one query takes 6 times as long with brute force, 21 times with IVF and 16 times with HNSW.
6. *Right for 4 threads* (5% above Amdahl's law), *wrong for 8:* the law promises a gain of 1.38x and we get 1.21x. That is 14% too
   much and not 25%, because the part that is split is small by then.
7. *Right.* 1.25x. Choosing the first centroids takes 61% of the time and is not split.
8. *Right.* Ours are 1.4, 2.3 and 3.8 times faster than OpenBLAS's. Both at once are slower than ours alone.

**What it shows.**

- **Use at most as many threads as there are fast cores: 4 here.** For a batch, 8 threads add at most 15% to brute force and 9% to HNSW at 100K,
  and they ruin IVF. For single queries from many threads, 8 are worse than 4 for every index, and for IVF and HNSW worse than 1. That matters
  for the REST API (step 29), where every request is a single query.
- **Why 8 threads can be slower than 1.** IVF runs Python code for every query, and only the thread that holds the GIL can do that. A separate
  test, not part of the script and with a browser open (so rough), changed only the cores or Python's switch interval, the time after which a waiting
  thread may ask for the GIL. IVF, 100K, one batch, queries per second:

| threads and cores | switch interval 5 ms (Python's default) | 0.05 ms |
|---|---:|---:|
| 1 thread | 3,310 | 3,301 |
| 4 threads, 4 fast cores | 8,040 | 8,194 |
| 8 threads, 4 fast and 4 slow cores | 1,257 | 2,934 |
| 8 threads, only the 4 fast cores | 5,906 | 6,150 |

  So the slow cores make most of the difference: the same 8 threads are 4.7 times faster without them. The waiting for the GIL adds to it, because
  a shorter interval helps much only there. This fits a slow core that holds the GIL while the fast ones wait, but the test does not prove it.
- **HNSW gains the most from threads,** because a whole chunk of queries is one compiled call without the GIL. Brute force is limited by reading
  memory.

**Limits.** One processor with two kinds of cores; with equal cores 8 threads may do much better. One dataset and one seed. LSH, PQ and IVF-PQ were
not measured; IVF-PQ has the same kind of Python loop as IVF.

## E13. LSH: tables, bits and multi-probe (step 24)

**Question.** How do recall, latency and memory depend on the number of tables L and of bits b? Does the formula
1 - (1 - p^b)^L, with p = 1 - angle / pi, predict the recall? What does multi-probe add, which also looks into the
buckets whose code differs in one uncertain bit? How does LSH compare with IVF and HNSW?

**Predictions** (written before any LSH code; 100K x 128, recall@10, one query at a time; L = 1, 4, 8, 16, 32 tables,
b = 8, 12, 16, 20 bits; multi-probe = 9 buckets per table instead of 1).

The formula, with the angles measured in our data (200 queries): expected recall / vectors scanned per query.

| data | b | L = 1 | L = 4 | L = 8 | L = 16 | L = 32 |
|---|---:|---:|---:|---:|---:|---:|
| clustered | 8 | 0.21 / 580 | 0.60 / 2,170 | 0.84 / 4,060 | 0.97 / 7,438 | 1.00 / 13,504 |
| clustered | 12 | 0.10 / 93 | 0.33 / 346 | 0.55 / 637 | 0.79 / 1,107 | 0.95 / 1,801 |
| clustered | 16 | 0.04 / 28 | 0.16 / 106 | 0.30 / 201 | 0.50 / 365 | 0.75 / 613 |
| clustered | 20 | 0.02 / 10 | 0.08 / 41 | 0.15 / 80 | 0.27 / 153 | 0.47 / 280 |
| random | 8 | 0.02 / 426 | 0.07 / 1,692 | 0.13 / 3,350 | 0.24 / 6,566 | 0.42 / 12,617 |
| random | 12 | 0.00 / 30 | 0.01 / 120 | 0.02 / 239 | 0.03 / 477 | 0.07 / 951 |
| random | 16 | 0.00 / 2 | 0.00 / 9 | 0.00 / 18 | 0.00 / 35 | 0.01 / 70 |
| random | 20 | 0.00 / 0 | 0.00 / 1 | 0.00 / 1 | 0.00 / 3 | 0.00 / 5 |

1. Without multi-probe, the measured recall is within 0.05 of this table at every setting.
2. The time per query is 0.05 to 0.1 ms plus about 0.1 us per vector scanned, as for IVF (E5).
3. Clustered data, recall >= 0.95: the fastest LSH setting is 3 to 10 times faster than brute force, and at least 1.5
   times slower than IVF and HNSW at the same recall.
4. Random data: no setting reaches 0.90, with or without multi-probe.
5. 9 buckets per table give as much recall as about 3 times as many tables with 1 bucket each.
6. With 8 bits multi-probe is not worth it: at equal recall, more tables scan fewer vectors. The fastest setting for
   recall >= 0.90 on clustered data uses multi-probe with 12 or 16 bits.
7. Building takes less than 1 s at every setting, so less than IVF (3.75 s at 100K).
8. Memory: 8 bytes per vector per table. 32 tables add 25.6 MB to the 64 MB of the vectors, 40%.
9. With 20 bits and 1 table more than half of the queries on clustered data get fewer than 10 results.

1, 3, 4 and 8 follow from the table or by counting; 2, 5, 6, 7 and 9 are guesses.

Added later, before the full run but after a trial (all settings on 2K vectors, four settings on 100K), when the sweep
got 2, 3 and 5 buckets per table and a comparison at equal recall:

10. Each extra bucket helps less than the one before it, at every number of bits, because the bits are flipped in the
    order of their doubt.
11. At equal recall with 12 or 16 bits, 9 buckets per table need at most a third of the memory of extra tables, and the
    time per query is within 25%.
12. At equal recall with 8 bits, multi-probe is at least 1.5 times slower than extra tables.

**Setup.** 100K x 128, clustered (100 clusters) and random, seed 0, l2, k = 10, 1,000 queries, each asked once and
alone. Every index uses 1 thread, to build and to search: one BLAS thread, no `n_threads`, and one performance core
for the whole program. IVF has 256 cells and HNSW its default settings, both built and measured in the same run.
Clustered data gets 1, 2, 3, 5 and 9 buckets per table, random data 1 and 9.

- *The formula* is computed for each true neighbour at its own angle, and then averaged over all neighbours of all
  queries. The formula at the average angle would be something else: for 16 bits, 1 table and two neighbours at 10
  and 60 degrees it says 0.03, but the two are found with probability 0.40 and 0.002, on average 0.20.
- *Equal recall:* for a multi-probe setting the formula says how many tables with 1 bucket each have the same
  recall. That index is built too, and the two are timed one right after the other.
- Brute force: 2.81 ms per query before the sweep on clustered data and 2.80 after it; 2.79 and 2.75 on random data.

**Command.** `python benchmarks/bench_lsh.py` (227 s) → `benchmarks/results/lsh.csv`, `lsh_equal.csv`,
`lsh_bits.csv`, `benchmarks/plots/lsh.png`.

**Result 1: tables and bits, 1 bucket per table, clustered** (recall@10 / vectors scanned / ms per query):

| b | L = 1 | L = 4 | L = 8 | L = 16 | L = 32 |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.209 / 590 / 0.13 | 0.618 / 2,179 / 0.30 | 0.857 / 4,117 / 0.48 | 0.976 / 7,595 / 0.99 | 0.999 / 13,359 / 1.77 |
| 12 | 0.092 / 95 / 0.06 | 0.336 / 367 / 0.10 | 0.583 / 687 / 0.16 | 0.811 / 1,146 / 0.22 | 0.954 / 1,771 / 0.29 |
| 16 | 0.041 / 26 / 0.05 | 0.178 / 121 / 0.06 | 0.312 / 219 / 0.08 | 0.512 / 377 / 0.11 | 0.752 / 620 / 0.16 |
| 20 | 0.020 / 11 / 0.05 | 0.086 / 45 / 0.05 | 0.155 / 84 / 0.06 | 0.278 / 154 / 0.08 | 0.472 / 280 / 0.10 |

- *The formula predicts the recall:* measured minus formula is between -0.004 and +0.033 on clustered data and
  between -0.001 and +0.006 on random data. The vectors scanned are within 14% of it,
  wherever it expects at least 10.
- *One bit:* over 20 million pairs per dataset, the share of equal bits is within 0.006 of 1 - angle / pi in every
  step of 10 degrees.
- *Memory:* 8 bytes per vector per table, so 0.8 MB per table. *Building:* 0.06 s for 1 table, 0.40 to 0.57 s for 32.

![Recall by tables, by memory, and against IVF and HNSW](benchmarks/plots/lsh.png)

**Result 2: more buckets per table, 16 tables, clustered** (recall@10 / ms per query; the memory is 12.9 MB
everywhere, because more buckets need no more of it):

| b | 1 bucket | 2 | 3 | 5 | 9 |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.976 / 0.99 | 0.999 / 1.85 | 1.000 / 2.60 | 1.000 / 3.77 | 1.000 / 5.35 |
| 12 | 0.811 / 0.22 | 0.948 / 0.29 | 0.980 / 0.35 | 0.995 / 0.46 | 0.999 / 0.66 |
| 16 | 0.512 / 0.11 | 0.727 / 0.16 | 0.828 / 0.19 | 0.908 / 0.23 | 0.954 / 0.26 |
| 20 | 0.278 / 0.08 | 0.446 / 0.11 | 0.553 / 0.12 | 0.672 / 0.14 | 0.770 / 0.17 |

**Result 3: multi-probe against extra tables at equal recall, clustered** (multi-probe / extra tables with 1 bucket):

| bits | tables x buckets | extra tables | recall@10 | scanned | ms | memory, MB | build, s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 x 3 | 10 | 0.906 / 0.911 | 5,728 / 5,066 | 0.76 / 0.66 | 3.2 / 8.0 | 0.10 / 0.16 |
| 8 | 4 x 9 | 15 | 0.969 / 0.971 | 14,633 / 7,206 | 1.98 / 0.90 | 3.2 / 12.1 | 0.10 / 0.20 |
| 8 | 8 x 3 | 20 | 0.989 / 0.991 | 10,603 / 9,156 | 1.48 / 1.22 | 6.4 / 16.1 | 0.13 / 0.25 |
| 12 | 4 x 3 | 10 | 0.637 / 0.655 | 867 / 811 | 0.19 / 0.18 | 3.2 / 8.1 | 0.09 / 0.23 |
| 12 | 4 x 9 | 17 | 0.812 / 0.826 | 1,773 / 1,191 | 0.28 / 0.22 | 3.2 / 13.7 | 0.09 / 0.35 |
| 12 | 8 x 3 | 21 | 0.877 / 0.879 | 1,496 / 1,362 | 0.26 / 0.24 | 6.4 / 16.9 | 0.13 / 0.30 |
| 12 | 8 x 9 | 36 | 0.967 / 0.967 | 3,088 / 1,913 | 0.43 / 0.31 | 6.4 / 29.0 | 0.13 / 0.51 |
| 12 | 16 x 3 | 41 | 0.980 / 0.979 | 2,357 / 2,083 | 0.35 / 0.32 | 12.9 / 33.1 | 0.23 / 0.61 |
| 12 | 16 x 9 | 74 | 0.999 / 0.999 | 5,077 / 3,044 | 0.69 / 0.49 | 12.9 / 59.7 | 0.24 / 1.12 |
| 16 | 4 x 3 | 11 | 0.382 / 0.402 | 286 / 288 | 0.10 / 0.10 | 3.2 / 8.9 | 0.09 / 0.19 |
| 16 | 4 x 9 | 19 | 0.575 / 0.571 | 506 / 429 | 0.14 / 0.12 | 3.2 / 15.4 | 0.09 / 0.31 |
| 16 | 8 x 3 | 21 | 0.605 / 0.603 | 483 / 459 | 0.14 / 0.13 | 6.5 / 17.0 | 0.14 / 0.32 |
| 16 | 8 x 9 | 38 | 0.807 / 0.805 | 811 / 690 | 0.20 / 0.17 | 6.5 / 30.7 | 0.14 / 0.61 |
| 16 | 16 x 3 | 41 | 0.828 / 0.831 | 747 / 723 | 0.19 / 0.18 | 12.9 / 33.1 | 0.25 / 0.64 |
| 16 | 16 x 9 | 74 | 0.954 / 0.956 | 1,163 / 978 | 0.26 / 0.24 | 12.9 / 59.8 | 0.26 / 1.26 |

Extra tables are a little faster in every row, and multi-probe needs 21 to 40% of their memory. Three more settings
with 8 bits are left out: they find practically everything, so no number of tables is "equal".

**Result 4: the fastest setting for a recall, clustered** (LSH: the best of the sweep, up to 32 tables):

| recall@10 >= | index | setting | recall@10 | ms | faster than brute force | extra memory, MB | build, s |
|---:|---|---|---:|---:|---:|---:|---:|
| 0.90 | LSH, 1 bucket | 32 tables, 12 bits | 0.954 | 0.29 | 9.7x | 25.8 | 0.48 |
| | LSH, multi-probe | 16 tables, 16 bits, 5 buckets | 0.908 | 0.23 | 12.4x | 12.9 | 0.26 |
| | IVF | nprobe 4 | 1.000 | 0.26 | 10.7x | 1.7 | 2.42 |
| | HNSW | ef_search 50 | 0.957 | 0.09 | 32.6x | 15.3 | 9.23 |
| 0.95 | LSH, 1 bucket | 32 tables, 12 bits | 0.954 | 0.29 | 9.7x | 25.8 | 0.48 |
| | LSH, multi-probe | 32 tables, 16 bits, 3 buckets | 0.962 | 0.26 | 11.0x | 25.9 | 0.52 |
| 0.99 | LSH, 1 bucket | 32 tables, 8 bits | 0.999 | 1.77 | 1.6x | 25.7 | 0.40 |
| | LSH, multi-probe | 32 tables, 16 bits, 9 buckets | 0.997 | 0.34 | 8.2x | 25.9 | 0.52 |
| | HNSW | ef_search 100 | 0.992 | 0.13 | 22.2x | 15.3 | 9.23 |

IVF with nprobe 4 is also its fastest setting for 0.95 and 0.99, and HNSW with ef_search 50 for 0.95. IVF has no
setting between 0.877 (nprobe 2) and 1.000 (nprobe 4). For a recall of 1.000 LSH needs 0.74 ms, 2.8 times as long as
IVF. The smallest LSH index with a recall of 0.90 has 4 tables of 8 bits (3.2 MB) and takes 0.78 ms with 3 buckets.

**Result 5: random data.** With 1 bucket per table the best recall is 0.423. With 9 buckets one setting reaches 0.968
(32 tables, 8 bits), but it scans 67% of all vectors and takes 9.9 ms, 3.5 times as long as brute force. IVF stops at
0.610 (nprobe 64) and HNSW at 0.818 (ef_search 400).

**Result 6: queries of 1,000 that got fewer than 10 results** (1 bucket / 9 buckets per table). With 8 bits there were
none.

| data | b | L = 1 | L = 4 | L = 8 | L = 16 | L = 32 |
|---|---:|---:|---:|---:|---:|---:|
| clustered | 12 | 82 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| clustered | 16 | 491 / 46 | 16 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| clustered | 20 | 717 / 298 | 186 / 1 | 17 / 0 | 0 / 0 | 0 / 0 |
| random | 12 | 17 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| random | 16 | 993 / 159 | 615 / 0 | 65 / 0 | 0 / 0 | 0 / 0 |
| random | 20 | 1,000 / 999 | 1,000 / 881 | 1,000 / 333 | 999 / 4 | 943 / 0 |

**Against the predictions.**

1. *Right.* The largest difference from the table is 0.033 (clustered, 12 bits, 8 tables: 0.583 against 0.55).
2. *Right for 1 bucket per table:* 0.05 ms plus 0.13 us per vector scanned fits all settings within about 20%. With
   more buckets single settings are up to 41% off.
3. *Right about HNSW, wrong about IVF.* The fastest LSH setting for 0.95 is 11 times faster than brute force and 3.0
   times slower than HNSW. But IVF takes the same time (0.26 ms). It has the better recall in that time, 1.000 against
   0.962.
4. *Wrong.* One setting reaches 0.968. It is useless, though: slower than brute force.
5. *Wrong, too low.* On clustered data 9 buckets are worth 3.5 to 5.1 times as many tables, on random data at least
   6.6 times. The neighbours are at larger angles there, so they have several other bits anyway, and the query's own
   bucket is not much better than the ones next to it.
6. *Right, with a catch.* The fastest setting for 0.90 has 16 bits and 5 buckets. With 8 bits extra tables do scan
   fewer vectors at equal recall. But the sweep stops at 32 tables: 74 tables with 1 bucket each reach
   0.956 in 0.24 ms (Result 3), as fast as the best multi-probe setting for 0.95 (0.26 ms).
7. *Right.* At most 0.57 s, against 2.42 s for IVF in this run.
8. *Right.* 25.7 to 25.9 MB for 32 tables, 40% of the vectors.
9. *Right.* 717 of 1,000.
10. *Right* for every number of bits and tables. With 16 bits and 1 table each extra bucket adds 0.034 at first, then
    0.024, 0.019 and 0.010 (the last two are averages over 2 and 4 buckets).
11. *Right about the memory:* 21 to 24%. *Right about the time with 16 bits* (8 to 17% slower), *wrong with 12 bits*
    (26 to 41% slower).
12. *Right for 9 buckets* (2.2 times slower), *wrong for 3 buckets* (1.15 and 1.22 times).

**What it shows.**

- **The formula is good enough to choose settings with.** It needs only the angles between some queries and their true
  neighbours, and no index. For IVF and HNSW we have no such formula and must build and measure.
- **Multi-probe saves memory, not time.** At equal recall extra tables were always a little faster, because each table
  shows the query's own bucket, the best one there is. But the price is high: 74 tables take 59.8 MB, nearly as much
  as the vectors (64 MB), to be 7% faster than 16 tables with 9 buckets (12.9 MB).
- **More bits go well with more buckets.** With 8 bits 9 buckets are the own one and every possible flip of one bit,
  including those nobody doubts. With 16 bits they are the 8 most doubtful flips, and the buckets are small.
- **LSH loses to HNSW, and to IVF on memory.** HNSW is about 3 times faster at the same recall. IVF takes about the
  same time, with 1.7 MB instead of 12.9 to 25.9. LSH is the quickest to build: 0.26 to 0.52 s, against 2.42 and
  9.23 s.
- **The default was changed from 1 to 3 buckets per table** because of this experiment. 16 tables of 12 bits have a
  recall of 0.811 in 0.22 ms with 1 bucket, and of 0.980 in 0.35 ms with 3, with the same memory. A small separate check (not part of the
  script) shows why the default should not have 16 bits: with 1,000 clustered vectors, 16 tables and 9 buckets, 58 of
  300 queries got fewer than 10 results. With 12 bits it was 52 with 1 bucket and none with 3. On 1,000 random
  vectors, though, 31 of 300 still got fewer with 3 buckets.

**Limits.** One seed, two synthetic datasets, one size and one metric. The clusters are well separated, and all true
neighbours are at similar angles (26 to 41 degrees), so averaging the formula over them changes little here (less than
0.01). On real text it may matter more. Timings of the same setting in Result 2 and Result 3 differ by up to 9%, so
smaller differences in time mean little in a single row; that extra tables are faster in all 15 rows means more.

## E14. Scalar int8 quantization: Flat and HNSW (step 25)

**Question.** Every number of a stored vector is rounded to one of 256 levels between the smallest and the largest value
of its dimension, and kept in 1 byte instead of 4. What does that do to memory, to the time per query and to recall, for
brute force and for HNSW?

**Predictions** (written before any code of the step; 128 dimensions, l2, recall@10, one query at a time, 1 thread):

1. The rounding error is never more than half a step, and on average (root mean square) step / sqrt(12) = 0.29 steps.
2. Flat at 100K: recall 0.96 to 0.98 on both datasets. All true top 10 are in the int8 top 20.
3. Memory at 100K: Flat 64.0 → 25.6 MB (2.5 times less), HNSW 79.3 → 40.9 MB (1.9 times). Only the vectors shrink 4 times;
   ids, norms and links stay.
4. Flat, one query at a time: int8 is 2 to 4 times faster than float32 at 100K, because the time goes into reading
   memory. At 10K, where the vectors (5 MB) fit into the processor's cache, it is less than 1.5 times faster.
5. Flat, 32 queries at a time: nearly no gain at 100K (between 0.8 and 1.2 times). One matrix multiply already uses
   every vector for many queries once it is in the cache.
6. HNSW at 100K, clustered: with ef_search 50 the int8 recall is at most 0.02 lower. With a larger ef_search it does not
   go above the recall of int8 brute force, about 0.97, however long it searches.
7. HNSW searches take 10 to 30% less time at 100K: a vector is 2 cache lines (of 64 bytes) instead of 8.
8. Building HNSW takes up to 1.5 times as long, because choosing links compares two stored vectors, and both have to be
   converted back.
9. One vector with the value 100 in every dimension lowers the recall of Flat on clustered data to about 0.7.

1 is arithmetic and 3 is counting. 2, 4 (only 100K) and 9 were informed by a trial with NumPy on 200 queries, with a
browser open. 5 to 8 are guesses.

**Trials of what we did not choose** (100K, 200 to 500 queries, not part of the script). Brute force on codes, recall@10; the first two rows
are the finished version on the same queries:

| what | clustered | random |
|---|---:|---:|
| l2 | 0.969 | 0.977 |
| cosine | 0.968 | 0.980 |
| cosine, without dividing by the rounded vector's length | 0.946 | 0.979 |
| l2, one range for all dimensions | 0.965 | |
| l2, 4 bits instead of 8 | 0.613 | |

**Setup.** Clustered (100 clusters) and random data, 10K and 100K x 128, seed 0, l2, k = 10, 1,000 queries. One thread for everything, on one
performance core. float32 and int8 are timed one right after the other. Brute force with float32: 2.812 ms before and 2.793 after the run.

**Command.** `python benchmarks/bench_int8.py` (206 s) → `benchmarks/results/int8.csv`, `int8_scan.csv`, `int8_recall.csv`,
`benchmarks/plots/int8.png`.

**Result 1: brute force,** float32 / int8:

| data | N | recall@10 | ms, one at a time | faster | ms, 32 at a time | faster | MB, whole index |
|---|---:|---:|---:|---:|---:|---:|---:|
| clustered | 10,000 | 1.000 / 0.981 | 0.208 / 0.157 | 1.3x | 0.068 / 0.074 | 0.9x | 6.2 / 2.3 |
| clustered | 100,000 | 1.000 / 0.970 | 2.812 / 1.147 | 2.5x | 0.756 / 0.797 | 0.9x | 64.0 / 25.6 |
| random | 10,000 | 1.000 / 0.982 | 0.193 / 0.155 | 1.2x | 0.067 / 0.074 | 0.9x | 6.2 / 2.3 |
| random | 100,000 | 1.000 / 0.978 | 2.742 / 1.146 | 2.4x | 0.723 / 0.761 | 1.0x | 64.0 / 25.6 |

**Result 2: HNSW, 100,000 vectors,** float32 / int8. Whole index 79.3 / 40.9 MB. Building: 14.49 / 12.06 s (clustered), 50.76 / 48.66 s (random).

| ef_search | clustered: recall@10 | ms | int8 takes | random: recall@10 | ms | int8 takes |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.658 / 0.656 | 0.061 / 0.046 | -24% | 0.155 / 0.151 | 0.067 / 0.056 | -17% |
| 20 | 0.818 / 0.816 | 0.075 / 0.059 | -20% | 0.247 / 0.240 | 0.100 / 0.079 | -21% |
| 50 | 0.957 / 0.938 | 0.117 / 0.089 | -24% | 0.402 / 0.404 | 0.187 / 0.141 | -25% |
| 100 | 0.992 / 0.965 | 0.161 / 0.122 | -24% | 0.552 / 0.556 | 0.314 / 0.242 | -23% |
| 200 | 0.998 / 0.970 | 0.224 / 0.175 | -22% | 0.696 / 0.699 | 0.604 / 0.445 | -26% |
| 400 | 1.000 / 0.970 | 0.318 / 0.261 | -18% | 0.818 / 0.818 | 1.211 / 0.910 | -25% |

At 10K, where float32 vectors fit into the cache, int8 takes only 4 to 10% less time.

**Result 3: all dot products with 100,000 vectors,** ms per query. BLAS cannot multiply bytes, so there are two ways to use codes.

| queries at a time | float32 | int8, compiled loop | int8, decoded in blocks |
|---:|---:|---:|---:|
| 1 | 2.332 | 0.688 | 2.027 |
| 4 | 1.210 | 0.695 | 1.475 |
| 8 | 0.737 | 0.705 | 0.866 |
| 16 | 0.488 | 0.723 | 0.549 |
| 32 | 0.357 | 0.711 | 0.414 |

The loop wins up to 8 queries and the blocks from 16 on, which confirms the switch in `flat._code_dots`.

**Result 4: brute force on codes, 100,000 vectors:**

| data | metric | recall@10 | true top 10 among the int8 top 20 |
|---|---|---:|---:|
| clustered | l2 | 0.970 | 1.000 |
| clustered | cosine | 0.969 | 1.000 |
| clustered | dot | 0.976 | 1.000 |
| clustered | l2, one more vector with the value 100 in every dimension | 0.698 | 0.903 |
| random | l2 | 0.978 | 1.000 |
| random | cosine | 0.980 | 1.000 |
| random | dot | 0.979 | 1.000 |

The largest rounding error is 0.5000 steps, the root mean square 0.2886.

**Against the predictions.**

1. *Right.* 0.5000 and 0.2886 steps (1 / sqrt(12) = 0.2887).
2. *Right.* 0.970 and 0.978, and all true top 10 are in the int8 top 20.
3. *Right.* 25.6 and 40.9 MB.
4. *Right.* 2.5 and 2.4 times faster at 100K, 1.3 and 1.2 times at 10K.
5. *Right.* 0.9 and 1.0 times: no gain.
6. *Right, but only just.* With ef_search 50 the recall is 0.019 lower (0.02 allowed). It ends at 0.970, exactly the recall of int8 brute force.
7. *Right.* 17 to 26% less time.
8. *Wrong.* Building is not slower but faster: 17% on clustered and 4% on random data. Converting two vectors back seems to cost less than
   reading a quarter of the memory saves. That reason is a guess, it was not measured.
9. *Right.* 0.698.

**What it shows.**

- **int8 costs about 3 of 100 neighbours and saves 2.5 times the memory of brute force, 1.9 times that of HNSW.** One query at a time also gets
  faster, because less memory is read. Many queries at a time do not.
- **For HNSW, compare at equal recall.** On clustered data int8 is faster up to a recall of about 0.95. There float32 with ef_search 50 (0.957 in 0.117 ms) and
  int8 with 100 (0.965 in 0.122 ms) meet. Above 0.97 only float32 gets there.
- **The rounding does not hurt the graph.** Measured against int8 brute force, HNSW on codes has the recall that float32 has against the true
  neighbours (0.962 and 0.957 with ef_search 50). What is lost is lost by the distances.
- **The lost neighbours are close:** all of them are in the int8 top 20. Scoring those 20 again with exact vectors would bring them back.

**Limits.** One seed and two synthetic datasets, whose dimensions all have similar ranges. One extreme vector is enough to lose 27 more
of 100 neighbours, so real data has to be checked for outliers (step 30).

## E15. Product Quantization: bytes per vector and training size (step 26)

**Question.** A vector is cut into m pieces, and every piece is replaced by the number of the nearest of 256 centroids: m
bytes per vector. How do recall, time, memory and build time depend on m? How many training vectors do the centroids
need? Is the correlation with the true distances a good measure of quality?

**Predictions** (written before any code of the step; 100K x 128, l2, m = 4, 8, 16, 32, 1 thread):

1. Memory: m bytes per vector, 32 times less than float32 at m = 16. A whole index at m = 16 takes 14.6 MB, only 4.4 times
   less than Flat (64.0 MB), because ids and lengths stay.
2. Recall@10 is poor without re-ranking: below 0.15 at m = 16 and 0.25 to 0.45 at m = 32, on both datasets.
3. On clustered data the correlation of all distances is above 0.9 for every m, on random data only for m = 32. It says little
   about recall: among the 1,000 nearest vectors it is much lower.
4. Clustered data, m = 16: at least 85% of the true top 10 are among the 500 best, so re-ranking (step 27) can work.
5. One query takes about 0.03 ms per byte of code, plus about 0.1 ms for the tables. At m = 16 that is 4 to 5 times faster than
   float32 brute force, and about as fast as int8.
6. 32 queries at a time gain nothing, because every query has its own tables. At m = 16 that makes PQ slower per query than
   float32, which has the matrix multiply.
7. More than about 10,000 training vectors (40 per centroid) hardly help: less than 0.02 in recall@10 at m = 16.
8. The build time grows in proportion to the training vectors, and more slowly than m.

1 is counting. 2 to 5 were informed by a trial with 100 queries, 10,000 training vectors and 10 rounds of k-means, with a
browser open. 6 to 8 are guesses.

Added after that trial, when the comparison with picking at random was added. "At random" means: that many vectors of the
query's own cluster, without looking at them.

9. A cluster has about 1,000 vectors, so picking 100, 500 or 1,000 of them at random finds about 0.10, 0.50 and nearly 1.00 of
   the true top 10. This is counting.
10. So finding them among the best 1,000 proves nothing on clustered data: random picks do as well as every m. Among the best
    500, m = 4 (0.65 in the trial) is only a little better than chance. Among the best 100, m = 16 is about 4 times better
    than chance (0.42 against 0.10).

**Setup.** 100K x 128, clustered (100 clusters) and random, seed 0, l2, k = 10, 1,000 queries. One thread for everything, on one performance core.
Brute force with float32: 2.796 ms before and 2.754 after on clustered data, 2.778 and 2.759 on random data.

**Command.** `python benchmarks/bench_pq.py` (150 s) → `benchmarks/results/pq.csv`, `pq_training.csv`, `benchmarks/plots/pq.png`.

**Result 1: recall,** the share of the true top 10 among the best 10, 100, 500 and 1,000, and the correlation of the estimated distances with
the true ones:

| data | m | best 10 (recall@10) | best 100 | best 500 | best 1,000 | correlation, all | among the 1,000 nearest |
|---|---:|---:|---:|---:|---:|---:|---:|
| clustered | 4 | 0.020 | 0.167 | 0.657 | 0.996 | 0.931 | 0.451 |
| clustered | 8 | 0.029 | 0.213 | 0.699 | 0.998 | 0.933 | 0.482 |
| clustered | 16 | 0.070 | 0.381 | 0.880 | 1.000 | 0.939 | 0.608 |
| clustered | 32 | 0.307 | 0.854 | 0.999 | 1.000 | 0.968 | 0.832 |
| *clustered* | *at random from the query's own cluster* | *0.010* | *0.100* | *0.501* | *0.989* | | |
| random | 4 | 0.012 | 0.056 | 0.158 | 0.236 | 0.526 | 0.148 |
| random | 8 | 0.040 | 0.161 | 0.361 | 0.477 | 0.621 | 0.225 |
| random | 16 | 0.137 | 0.447 | 0.737 | 0.842 | 0.763 | 0.352 |
| random | 32 | 0.427 | 0.920 | 0.998 | 1.000 | 0.924 | 0.612 |
| *random* | *at random from everywhere* | *0.000* | *0.001* | *0.005* | *0.010* | | |

- *"Among the best 1,000" proves nothing on clustered data.* A cluster has about 1,000 vectors, so knowing the right cluster is
  enough: 0.989 without looking at a single vector. Among the best 500, m = 4 (0.66) and m = 8 (0.70) are only a little better
  than chance (0.50). The best 100 show the difference: 0.38 for m = 16 and 0.85 for m = 32, against 0.10.
- *On random data PQ is far better than chance at every depth,* because there is no cluster that gives the answer away.
- *A correlation above 0.9 does not mean a good index.* On clustered data m = 16 has 0.94, and a recall of 0.07. The
  correlation mostly says that PQ knows which cluster is near. The order inside a cluster decides the recall.
- *On random data the check "above 0.9" fails* for m = 4, 8 and 16.

**Result 2: time and building** (clustered / random):

| index | ms, one query at a time | faster than float32 | ms per query, 32 at a time | build s |
|---|---:|---:|---:|---:|
| float32 | 2.796 / 2.778 | 1.0x | 0.767 / 0.722 | 0.04 / 0.03 |
| int8 | 1.136 / 1.100 | 2.5x / 2.5x | 0.812 / 0.763 | 0.06 / 0.05 |
| PQ, m = 4 | 0.549 / 0.498 | 5.1x / 5.6x | 0.543 / 0.492 | 0.75 / 0.98 |
| PQ, m = 8 | 0.651 / 0.622 | 4.3x / 4.5x | 0.637 / 0.607 | 1.24 / 1.79 |
| PQ, m = 16 | 0.873 / 0.854 | 3.2x / 3.3x | 0.845 / 0.824 | 2.75 / 3.22 |
| PQ, m = 32 | 1.321 / 1.301 | 2.1x / 2.1x | 1.289 / 1.271 | 6.04 / 5.97 |

That is 0.028 ms per byte of code plus about 0.44 ms that do not depend on m.

**Result 3: memory in MB,** 100K vectors, clustered:

| index | whole | codes | codebooks | ids, lengths, id -> row dict | original vectors kept |
|---|---:|---:|---:|---:|---:|
| Flat, float32 | 64.04 | | | 12.84 | 51.20 |
| PQ, m = 4 | 13.37 | 0.40 | 0.13 | 12.84 | 0 |
| PQ, m = 8 | 13.77 | 0.80 | 0.13 | 12.84 | 0 |
| PQ, m = 16 | 14.57 | 1.60 | 0.13 | 12.84 | 0 |
| PQ, m = 32 | 16.17 | 3.20 | 0.13 | 12.84 | 0 |

The codes are 32 times smaller than the vectors at m = 16, but the whole index only 4.4 times: 88% of it are the ids.

**Result 4: training vectors,** m = 16 (clustered / random):

| training vectors | recall@10 | among the best 500 | correlation, all | build s |
|---:|---:|---:|---:|---:|
| 256 | 0.088 / 0.131 | 0.909 / 0.716 | 0.880 / 0.766 | 0.70 / 0.71 |
| 1,024 | 0.076 / 0.136 | 0.896 / 0.723 | 0.927 / 0.769 | 0.82 / 0.83 |
| 2,560 | 0.072 / 0.129 | 0.888 / 0.732 | 0.935 / 0.768 | 1.12 / 1.15 |
| 10,240 (default) | 0.070 / 0.137 | 0.880 / 0.737 | 0.939 / 0.763 | 2.90 / 3.25 |
| 25,600 | 0.077 / 0.140 | 0.883 / 0.741 | 0.940 / 0.760 | 6.57 / 6.74 |

**Trials that the script does not repeat** (100K, a browser open: recalls are reliable, times are rough).

Re-ranking the best 500 of m = 16 with better vectors, for step 27 (clustered, 300 queries, one at a time; PQ alone has a recall of
0.074 on them, and the 500 hold 0.877 of the true top 10):

| where the better vectors are | recall@10 | ms to re-rank | MB per 100K vectors |
|---|---:|---:|---:|
| RAM, float32 | 0.877 | 0.06 | 51.2 in RAM |
| RAM, int8 | 0.869 | 0.08 | 12.8 in RAM |
| disk (memory-mapped), already in the system's cache | 0.877 | 0.06 | 51.2 on disk |
| disk, not in the cache (the first 40 queries only, so another recall) | 0.870 | 50 | 51.2 on disk |

- *65,536 training vectors* (m = 16, clustered, 500 queries) give a recall of 0.077 in 15.7 s, and 10,240 give 0.078 in 3.2 s.
- *Cosine, m = 16* (200 queries), with and without dividing by the rounded vector's length: 0.081 and 0.062 on clustered
  data, 0.188 and 0.181 on random data. The lengths are 0.81 to 1.01 and 0.71 to 0.94.

**Against the predictions.**

1. *Right.* 14.57 MB at m = 16, 4.4 times less than Flat.
2. *Right.* 0.070 and 0.137 at m = 16, 0.307 and 0.427 at m = 32.
3. *Right.* At least 0.931 on clustered data, and only m = 32 is above 0.9 on random data. Among the 1,000 nearest it is 0.15 to 0.83.
4. *Right.* 0.880.
5. *Right per byte, wrong about the rest.* 0.028 ms per byte, but the part that does not depend on m takes 0.44 ms and not 0.1. So m = 16 is 3.2 times
   faster than float32, not 4 to 5 times, and 1.3 times faster than int8, not equal. I had counted the tables only. Every index also has to
   pick the best 10 of 100,000 distances: int8 brute force spends 0.46 ms outside its dot products too (E14: 1.147 - 0.688).
6. *Right.* 32 at a time save 1 to 4%, and at m = 16 PQ is then slower than float32 (0.845 against 0.767 ms).
7. *Right.* 25,600 give 0.007 and 0.003 more than 10,240.
8. *Partly.* The build time grows with the training vectors, but not in proportion, because about 0.7 s do not depend on them. It grows more slowly than m on
   random data (6.1 times for 8 times the m), but not on clustered data (8.0 times).
9. *Right.* 0.100, 0.501 and 0.989.
10. *Right.* 0.996 against 0.989 among the best 1,000, 0.657 against 0.501 among the best 500 for m = 4, and 3.8 times chance among the
    best 100 for m = 16.

**What it shows.**

- **PQ alone is not an index to use on this data.** It is a fast and small first step. How good it is as one shows in the best 100 or
  500, not in recall@10 or in the correlation.
- **With 100K vectors the codes are no longer the problem:** half of the time at m = 16 does not depend on them, and 88% of the memory are ids.
- **256 training vectors are as good as 10,240 here,** although every one of them is then a centroid of its own. On clustered data they are even slightly
  better in recall, while the correlation is worse. Inside a cluster our synthetic data has no structure to learn. The default stays at
  10,240, because real data may have more; to be tested at step 30.

**Limits.** One seed, two synthetic datasets and one size.

## E16. IVF-PQ with re-ranking, against IVF with int8 (step 27)

**Question.** IVF-PQ scores the vectors of the probed cells by 16-byte codes of their residuals, then computes the distances of the
best `rerank` again with better vectors: int8 or float32 in RAM, memory-mapped from the disk, or none. How do recall and time
depend on `rerank` and nprobe? Is it better than IVF that reads int8 vectors directly, at equal recall? What does it need in RAM
and on disk?

**Predictions** (written before any code of the step; 100K x 128, l2, k = 10, 256 cells, m = 16, 1 thread):

1. Memory for what stands for a vector: 148 bytes with int8 (16 of codes, 4 for a length, 128), 532 with float32, 20 with none. IVF
   needs 128 with int8 and 512 with float32. So with int8 in RAM, IVF-PQ needs *more* memory than IVF with int8.
2. Clustered data, nprobe 4, re-ranked with float32: recall@10 of 0.30, 0.30, 0.67, 0.83 and 1.00 for `rerank` = 0, 10, 50, 100 and 500.
3. The same with int8: equal up to 100 (within 0.01), then it ends at 0.96 to 0.97, because that is all that int8 can do (E14).
4. `rerank` = 10 has the recall of 0: it sorts the same 10 vectors again.
5. Random data, nprobe 64: at most 0.55 with `rerank` = 500, because the cells hold only 0.61 of the true neighbours. A recall of 0.90
   is out of reach for m = 16 and `rerank` <= 500, whatever nprobe is.
6. Clustered data, at equal recall (0.90 and 0.95): IVF-PQ is 1.5 to 2.5 times *slower* than IVF with int8. Four cells hold about 2,000
   vectors, which int8 scores in a few hundredths of a ms, while IVF-PQ first has to make its table and in the end re-rank 500.
7. It gets better with more vectors to scan. IVF-PQ passes IVF with int8 somewhere between 2,000 and 10,000 scanned vectors.
8. Re-ranking from the disk, `rerank` = 500: about 50 ms for a query that finds nothing in memory, and the same as RAM (within 20%) once
   the file is in the system's cache. It takes 512 bytes per vector on disk (float32) and leaves 20 in RAM.

1 is counting. 2, 3 (at 100), 5 and 8 were informed by trials with 300 queries. 6 and 7 are estimates from the times in E14 and E15.

**A trial that the script does not repeat: the layout** (300 queries on clustered and 150 on random data, on battery and with a browser open, so
the times are rough and only their ratio counts). In the first version the codes were in the order of the rows, like the vectors in IVF. Scanning
100,000 of them took 6.3 ms, although looking them up took only 0.9: 1.9 ms went into sorting the row numbers and 2.2 into collecting codes and
lengths from all over the memory. Now the codes are kept in the order of the cells, and before re-ranking the candidates are chosen but not sorted:

| ms, rough | before | codes in cell order |
|---|---:|---:|
| clustered, nprobe 4 (1,607 scanned), `rerank` 500 | 0.57 ms | 0.32 ms |
| random, nprobe 256 (100,000 scanned), `rerank` 500 | 6.3 ms | 2.3 ms |

Everything below was measured with the codes in cell order.

**Setup.** 100K x 128, clustered (100 clusters) and random, seed 0, l2, k = 10, 256 cells for every IVF, m = 16. 1,000 queries, or 300 on random data,
each asked alone. One thread for everything, on one performance core. Brute force with float32: 2.79 ms before and 2.75 after on clustered
data, 2.78 and 2.85 on random data.

**Command.** `python benchmarks/bench_ivf_pq.py` (296 s) → `benchmarks/results/ivf_pq.csv`, `ivf_pq_equal.csv`, `ivf_pq_layout.csv`,
`ivf_pq_memory.csv`, `ivf_pq_disk.csv`, `benchmarks/plots/ivf_pq.png`.

**Result 1: `rerank`,** the candidates scored again with int8 / with float32. The last row is IVF without PQ, with vectors of the same kind.

| `rerank` | clustered, nprobe 4: recall@10 | ms | random, nprobe 64: recall@10 | ms |
|---:|---:|---:|---:|---:|
| 0 | 0.310 / 0.310 | 0.144 / 0.139 | 0.146 / 0.146 | 0.436 / 0.430 |
| 10 | 0.310 / 0.310 | 0.131 / 0.128 | 0.146 / 0.146 | 0.423 / 0.421 |
| 50 | 0.690 / 0.691 | 0.135 / 0.135 | 0.305 / 0.305 | 0.424 / 0.419 |
| 100 | 0.844 / 0.849 | 0.140 / 0.139 | 0.389 / 0.389 | 0.433 / 0.426 |
| 500 (default) | 0.969 / 0.999 | 0.185 / 0.199 | 0.556 / 0.556 | 0.473 / 0.476 |
| IVF | 0.970 / 1.000 | 0.185 / 0.263 | 0.618 / 0.618 | 1.306 / 3.429 |

**Result 2: equal recall.** The smallest nprobe that reaches the target; for IVF-PQ with the `rerank` that is then fastest.

| data | recall at least | index | nprobe | `rerank` | recall | vectors scanned | ms | against IVF, int8 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| clustered | 0.80 | IVF, float32 | 2 | | 0.877 | 865 | 0.198 | 1.25x |
| | | IVF, int8 | 2 | | 0.860 | 865 | 0.158 | 1.00x |
| | | IVF-PQ, int8 | 3 | 100 | 0.835 | 1,221 | 0.148 | 0.94x |
| | | IVF-PQ, float32 | 3 | 100 | 0.840 | 1,221 | 0.138 | 0.88x |
| clustered | 0.95 | IVF, float32 | 3 | | 0.983 | 1,221 | 0.239 | 1.30x |
| | | IVF, int8 | 3 | | 0.956 | 1,221 | 0.184 | 1.00x |
| | | IVF-PQ, int8 | 3 | 500 | 0.956 | 1,221 | 0.189 | 1.03x |
| | | IVF-PQ, float32 | 3 | 500 | 0.982 | 1,221 | 0.202 | 1.10x |
| random | 0.50 | IVF, float32 | 43 | | 0.501 | 16,842 | 2.125 | 2.22x |
| | | IVF, int8 | 43 | | 0.501 | 16,842 | 0.956 | 1.00x |
| | | IVF-PQ, int8 | 52 | 500 | 0.503 | 20,368 | 0.434 | 0.45x |
| | | IVF-PQ, float32 | 52 | 500 | 0.503 | 20,368 | 0.442 | 0.46x |
| random | 0.70 | IVF, float32 | 83 | | 0.701 | 32,497 | 4.100 | 2.50x |
| | | IVF, int8 | 83 | | 0.701 | 32,497 | 1.641 | 1.00x |
| | | IVF-PQ, int8 | 124 | 500 | 0.701 | 48,542 | 0.767 | 0.47x |
| | | IVF-PQ, float32 | 124 | 500 | 0.701 | 48,542 | 0.761 | 0.46x |
| random | 0.90 | IVF, float32 | 153 | | 0.902 | 59,878 | 6.523 | 2.40x |
| | | IVF, int8 | 156 | | 0.900 | 61,054 | 2.714 | 1.00x |
| | | IVF-PQ | not reached | | | | | |

0.90 on clustered data gives the same settings as 0.95; timed again, IVF-PQ with int8 is then at 1.07x and not 1.03x, so differences of a few percent mean
nothing. On random data IVF-PQ has a recall of 0.785 with all cells and `rerank` 500, so it cannot reach 0.90.

**Result 3: is that PQ, or the layout?** IVF keeps its vectors in the order in which they were added. The third column is a function written only for
this comparison, with the int8 vectors in cell order too (random data, `rerank` 500, ms):

| vectors scanned | IVF, int8 | IVF, int8, if it were in cell order | IVF-PQ |
|---:|---:|---:|---:|
| 1,577 | 0.193 | 0.110 | 0.185 |
| 3,138 | 0.306 | 0.143 | 0.205 |
| 6,272 | 0.437 | 0.208 | 0.245 |
| 12,544 | 0.743 | 0.318 | 0.322 |
| 25,078 | 1.360 | 0.594 | 0.484 |
| 50,142 | 2.350 | 1.180 | 0.772 |
| 100,000 | 4.161 | 2.887 | 1.364 |

- *Per scanned vector the codes win from about 12,500 on, by up to 2.1 times.* Below that, the tables and the re-ranking cost more.
- *At equal recall that is used up,* because IVF-PQ has to scan more cells. With the same layout, IVF with int8 would need about 0.41 ms
  for 0.50 and 0.77 ms for 0.70 on random data (read off between the rows above): the same as IVF-PQ. On clustered data
  it would be faster than IVF-PQ. So the factor of 2 in Result 2 comes from the layout, not from the codes.

**Result 4: bytes per vector in RAM, whole index,** and what it finds with its default settings (clustered; nprobe 4 for IVF and IVF-PQ):

| index | vectors, codes, codebooks | cells, lists, graph, tables | ids, lengths, id -> row dict | whole index | recall@10 | build s |
|---|---:|---:|---:|---:|---:|---:|
| Flat, float32 | 512.0 | 0.0 | 128.4 | 640.4 | 1.000 | 0.0 |
| Flat, int8 | 128.0 | 0.0 | 128.4 | 256.4 | 0.970 | 0.1 |
| PQ | 17.3 | 0.0 | 128.4 | 145.7 | 0.070 | 2.7 |
| IVF, float32 | 512.0 | 17.3 | 128.4 | 657.8 | 1.000 | 2.3 |
| IVF, int8 | 128.0 | 17.3 | 128.4 | 273.8 | 0.970 | 2.3 |
| IVF-PQ, none | 21.3 | 17.3 | 128.4 | 167.1 | 0.310 | 5.5 |
| IVF-PQ, int8 | 149.3 | 17.3 | 128.4 | 295.1 | 0.969 | 5.5 |
| IVF-PQ, float32 | 533.3 | 17.3 | 128.4 | 679.1 | 0.999 | 5.5 |
| HNSW, float32 | 512.0 | 152.5 | 128.4 | 793.0 | 0.957 | 14.9 |
| HNSW, int8 | 128.0 | 152.5 | 128.4 | 409.0 | 0.938 | 12.1 |
| LSH | 512.0 | 129.0 | 128.4 | 769.4 | 0.980 | 0.2 |

**Result 5: re-ranking from the disk** (clustered, nprobe 4, `rerank` 500; MB of the whole index; "first" is the first query after a load, the
median of 20 loads; "later" is after 1,000 queries):

| vectors for re-ranking | in RAM, MB | on disk, MB | first query, files cold, ms | read by it, MB | first query, files warm, ms | later queries, ms |
|---|---:|---:|---:|---:|---:|---:|
| int8, in RAM | 29.5 | 0 | 0.41 | 0 | 0.42 | 0.18 |
| int8, on the disk | 14.6 | 14.9 | 15.3 | 12.5 | 0.89 | 0.18 |
| float32, in RAM | 67.9 | 0 | 0.42 | 0 | 0.43 | 0.20 |
| float32, on the disk | 14.6 | 53.3 | 74.9 | 35.5 | 1.47 | 0.20 |

- *Cold:* the 500 candidates need 0.26 MB (float32), but 35.5 MB are read, because the system also reads what is around every page. With
  int8, one query reads nearly the whole file. These times vary from run to run: trials gave 20 and 28 ms (int8), 87 and 106 ms (float32).
- *Warm:* the file is in the system's cache. That is RAM too, but the system can take it back at any time. The first query still
  has to connect up to 500 pages to the program; after that it is as fast as RAM.
- *The 14.6 MB in RAM* are 146 bytes per vector for the whole index: 116.4 for the id -> row lookup, 16 for the codes, 8 for the cell
  lists, 4 for the lengths of the coded vectors and 1.3 for the codebooks. So 20 bytes per vector are the codes with their
  lengths, not the index. The ids by row, the cell of every row, the lengths of the store's vectors and the centroids (2.1 MB together) are
  on the disk with the vectors.

**Against the predictions.**

1. *Right.* But that counts only vectors and codes. The whole index takes 295, 679 and 167 bytes per vector (Result 4).
2. *Right.* 0.310, 0.310, 0.691, 0.849 and 0.999.
3. *Right.* At most 0.005 lower up to 100, then 0.969.
4. *Right.* 0.310 twice.
5. *First part just missed:* 0.556 and not at most 0.55, because the cells hold 0.618 of the true neighbours here. *Second part right:* 0.90 is out of reach.
6. *Wrong.* IVF-PQ is not 1.5 to 2.5 times slower but equal (1.03x to 1.07x). IVF with int8 has to collect its vectors from all over the memory, which I
   had not counted. With its vectors in cell order it would be faster than IVF-PQ here.
7. *Wrong.* It passes our IVF earlier, at about 1,600 scanned vectors, and an IVF with the same layout later, at about 12,500. I had said 2,000 to 10,000.
8. *Partly.* A cold query takes 75 ms with float32 and 15 ms with int8, not 50. With warm files later queries are as fast as in RAM, but the first one takes 2.1 (int8)
   and 3.4 times (float32) as long. The 20 bytes in RAM are only the codes with their lengths; the whole index keeps 146.

**What it shows.**

- **With 100K vectors IVF-PQ has no advantage over IVF with int8 that a better layout would not give too.** It is as fast on clustered data and twice as
  fast on random data, but the factor of 2 comes from the order of the codes, and the index is 8% larger.
- **It pays if the vectors do not fit into RAM.** Only the 500 candidates are read from the disk, and the RAM halves (14.6 against 27.4 MB for IVF with
  int8). The price is a slow first query. IVF can map its vectors too, but then has to read every vector that it scans; that was not measured.
- **`rerank` = 500 is a good default for clustered data:** 0.844 to 0.969 for 0.045 ms more. On random data the codes are too coarse: 500 is not enough.
- **The id -> row dict is now the largest part of every small index:** 116 of the 146 bytes. A smaller lookup would save more than any other code.

**Limits.** One seed, two synthetic datasets, one size. The advantage of PQ should grow with the number of vectors scanned, and millions of vectors were not
measured (planned with a real dataset). The layout comparison uses random data only.

## E17. The REST API: what HTTP costs, and how many searches at once (step 29)

**Question.** How much longer does a search take through HTTP than as a direct call, and where does the time go? How many searches should the server
run at the same time ("search places"): 1, 2, 4, 8 or 40? How long do searches pause while 1,000 vectors are inserted, and what happens to them during a build?

**Predictions** (written before any code of the step; clustered data, 128 dimensions, k = 10, server and clients on the same laptop):

1. With one client, HTTP adds 0.5 to 1.0 ms to a search. That does not depend on N or on the index (at most 20% apart).
2. So HNSW at 100K takes 5 to 8 times as long as a direct call, and brute force at 100K 1.2 to 1.35 times.
3. Less than 10% of the added time is reading and checking the JSON. The rest is Python code of the server: HTTP, finding the function, passing the work to a thread
   and back.
4. HNSW: at most 1,500 requests per second, whatever the number of search places, because the server's own Python code runs on one core at a time. 1, 2 and 4 places are within
   10% of each other. 8 and 40 are at most 20% worse: requests arrive too slowly for many searches to run at once.
5. Brute force at 100K: 4 places answer 2.2 to 2.8 times as many requests as 1. 40 places answer at most half as many as 4.
6. While 1,000 vectors are inserted into an index of 100K, the longest search takes 0.15 to 0.3 s with HNSW and at most 0.1 s with brute force.
7. While HNSW is built from 100K vectors, searches go on, but the median search takes at least 5 ms: our compiled insert does not give back the GIL, and a thread
   that wants it waits up to 5 ms every time.

Three things were known before: reading a query of 128 numbers from JSON takes 0.024 ms and 1,000 vectors 26 ms (rough test), building HNSW from 100K vectors takes 15 s, and the
results of E12 for direct calls from several threads.

**Changed after the predictions.** `insert_node`, the compiled insert of HNSW, gives the GIL back now (`nogil=True`). So the reason in prediction 7 no longer holds for the
code as it is, and 7 has to be judged with that one word taken out again.

**Trials so far** (rough: one or two runs each, with a browser open, so they decide nothing):

- HTTP adds about 1 ms to a search (2K and 5K vectors, one client). An empty request takes 0.22 ms.
- Searches per second with 40 clients at 100K, two runs, for 1, 2 and 4 search places: about 168, 352 and 350 with brute force, and 684, 766 and 506 with HNSW. So 2 places may be
  a better default than 4.
- At 5K vectors, brute force with 4 places answered 1,125 searches per second when OpenBLAS had 16 threads, and 435 when it had one. We do not know why, and it was a
  single run. The full benchmark does the same at 100K. Until then `OPENBLAS_NUM_THREADS=1` in the README is not certain to be the best choice for the server.
- The longest search during an insert of 1,000 vectors, with only 5K stored: 33 ms with brute force and 114 ms with HNSW.
- Brute force searched by one client while HNSW is built from 40K vectors, two runs each:

| `insert_node` | usual search | median during the build | longest | build | searches meanwhile |
|---|---:|---:|---:|---:|---:|
| keeps the GIL | 2.5 to 3.3 ms | 86 to 103 ms | 217 to 233 ms | 4.3 s | 41 to 56 |
| gives it back | 2.1 to 2.8 ms | 2.2 to 2.3 ms | 5 to 7 ms | 6.2 to 6.7 s | 2,666 to 2,864 |

- The first HNSW search of a new server: 24 ms with the warm-up, 122 ms without, and 4.2 s without it when nothing is compiled yet.

**Results.** Not measured yet: only the trials above, and a quick run of the script on 5K vectors. `python benchmarks/bench_api.py` writes the results (about 3 min).
Still to be decided with them: 2 or 4 search places as the default, and how long searches pause during an insert at 100K.

## E18. Real vectors: what embedding costs, and which index suits 7,000 chunks (step 32)

**Question.** How long does MiniLM need per chunk and per question? How do brute force, IVF and HNSW compare on real text vectors, in build time, search time and recall? And three
questions that earlier steps left open, because our synthetic data could not answer them: is M = 32 worth it for HNSW (E8), does int8 lose more on real vectors (E14), and does PQ need more
than 256 training vectors (E15)?

**Predictions** (written before any code of the step; cosine, 384 dimensions, k = 10; 300 papers are left out of the index and their titles are the queries, so about 7,100 chunks are stored):

1. Embedding: 10 to 25 ms per chunk in batches of 32, so 1.5 to 3 minutes for all. One question (a title, about 16 tokens) alone: 4 to 10 ms.
2. Brute force: 0.35 to 0.65 ms per query. That follows from 0.17 ms for 10K vectors of 128 numbers: 2.1 times as many numbers, and they no longer fit into the fast part of the cache.
3. HNSW with default settings (M 16, ef_construction 100, ef_search 50): 0.10 to 0.20 ms and a recall@10 of 0.96 to 0.99. Its build takes 1 to 2 s.
4. IVF with default settings (84 cells, nprobe 8): recall@10 of 0.80 to 0.92. That is less than on our synthetic clusters, because topics of papers overlap.
5. So HNSW is 3 to 5 times as fast as brute force, but the whole way from a question to its chunks gets less than 10% faster, because embedding the question takes most of the time.
6. HNSW with M = 32: at most 0.01 more recall than M = 16 at the same ef_search, and not faster at equal recall.
7. int8 loses 0.01 to 0.03 of recall@10 with brute force, as on synthetic data (0.970 there). No dimension has outliers that make it much worse.
8. PQ with 48 bytes, 8 dimensions per piece: recall@10 between 0.45 and 0.65 without re-ranking. With all vectors for training instead of 256 it is at least 0.05 better, unlike on
   synthetic data, because real vectors have structure to learn.

What was known before: the number of tokens per chunk (184 in the middle, step 31) and the results on synthetic data. 1 and 8 are guesses; no model was run.

**Trials so far.** The recall numbers below are final: they depend on the data and the seed, not on how busy the computer is. The times are rough: one run of `--quick` with a browser open,
on battery. 7,111 chunks are stored, and the queries are 300 titles.

| index | setting | recall@10 | recall@1 | ms per query (rough) |
|---|---|---:|---:|---:|
| brute force | | 1.000 | 1.000 | 0.66 |
| brute force, int8 | | 0.997 | 1.000 | 0.38 |
| IVF, 84 cells | nprobe 4 | 0.806 | 0.900 | 0.26 |
| | nprobe 8 (default) | 0.911 | 0.970 | 0.37 |
| | nprobe 16 | 0.958 | 0.987 | 0.60 |
| | nprobe 32 | 0.992 | 0.997 | 0.99 |
| HNSW, M = 16 | ef_search 10 | 0.867 | 0.947 | 0.10 |
| | ef_search 20 | 0.939 | 0.963 | 0.13 |
| | ef_search 50 (default) | 0.989 | 0.997 | 0.22 |
| | ef_search 100 | 0.998 | 1.000 | 0.31 |
| HNSW, M = 32 | ef_search 10 | 0.884 | 0.953 | 0.11 |
| | ef_search 20 | 0.953 | 0.980 | 0.13 |
| | ef_search 50 | 0.992 | 0.997 | 0.21 |
| | ef_search 100 | 0.999 | 1.000 | 0.32 |
| HNSW, int8 | ef_search 50 | 0.986 | 1.000 | 0.16 |
| PQ, 48 bytes | 256 vectors for training | 0.680 | 0.503 | 0.38 |
| | 1,024 | 0.699 | 0.537 | 0.38 |
| | 4,096 | 0.728 | 0.650 | 0.37 |
| | all 7,111 (default) | 0.742 | 0.630 | 0.38 |

- **int8 loses almost nothing on these vectors:** 0.003 of recall@10, against 0.030 on synthetic data. Its worry, an extreme value that makes all steps of a dimension wide, does not occur: every
  dimension reaches over 6.3 to 8.9 standard deviations. (Three of the 384 dimensions are 0 in every vector. That is how the model is.)
- **PQ does learn something here:** all vectors for training instead of 256 give 0.062 more recall. On synthetic data they gave nothing.
- **IVF needs many cells:** 8 of 84 for 0.911, and at 0.99 it is slower than brute force. Real topics have no clear borders.
- **Embedding all 7,555 chunks took 224 s,** 30 ms each, with 4 threads and other programs running. Larger batches did not help on this processor: in two rounds, 21 to 24 ms per chunk
  with 8 at a time, 26 to 33 with 32, and 36 to 39 with 96. So 8 is the default. One question takes about 5 ms, many times as long as any of these searches.

**Results.** The full benchmark was not run yet: `python benchmarks/bench_rag.py` (about 2 min) measures the times properly. The predictions are judged with it.
