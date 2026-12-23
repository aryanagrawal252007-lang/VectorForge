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
call time / 100. Build time and memory (vectors + ids + stored norms; the id dict, ~74 B per
vector, is not counted) recorded too. Recall is 1.0 by construction. BLAS: 1 thread.

**Command.** `python benchmarks/bench_flat.py` (about 40 s) →
`benchmarks/results/flat.csv`, `benchmarks/plots/flat_qps.png`.

**Result** (metric l2; cosine and dot are within ~25% of these, mostly run-to-run noise; see CSV):

| N | D | single query (ms) | batch (ms / query) | single QPS | batch QPS | batch gain | memory |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 32 | 0.106 | 0.013 | 9,483 | 80,242 | 8.5× | 0.1 MB |
| 10,000 | 32 | 0.182 | 0.076 | 5,495 | 13,175 | 2.4× | 1.4 MB |
| 100,000 | 32 | 1.78 | 1.03 | 562 | 973 | 1.7× | 14 MB |
| 1,000 | 128 | 0.113 | 0.015 | 8,821 | 66,448 | 7.5× | 0.5 MB |
| 10,000 | 128 | 0.321 | 0.109 | 3,115 | 9,198 | 3.0× | 5.2 MB |
| 100,000 | 128 | 4.62 | 1.16 | 216 | 861 | 4.0× | 52 MB |
| 1,000 | 384 | 0.165 | 0.024 | 6,056 | 42,485 | 7.0× | 1.6 MB |
| 10,000 | 384 | 0.951 | 0.196 | 1,051 | 5,091 | 4.8× | 15.5 MB |
| 100,000 | 384 | 11.27 | 2.17 | 89 | 460 | 5.2× | 155 MB |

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
  single query 11.9x slower; at N = 100K, D 128 → 384 made it 2.4x slower. A single query at
  100K × 384 reads 155 MB in 11 ms (≈14 GB/s): it is limited by memory bandwidth, not arithmetic.
- **Small N has a floor of ~0.1 ms per single query**: Python plus about 20 small NumPy calls,
  whatever the data size. Batching shares that cost, so batches win most at N = 1K (7-10x).
- **Batching helps most when D is large**: one matrix multiply reuses each stored vector for all
  100 queries (5.2x at 100K × 384). At D = 32 the O(N) top-K per query dominates and batching
  cannot share it (1.7x at 100K × 32).
- **The metric hardly matters**: all three are one matrix multiply plus cheap elementwise work.
- **The bar to beat**: at 100K × 128, 216 queries/s one at a time and 861 batched; at 100K × 384,
  89 and 460. An approximate index is only worth it if it is much faster at high recall.

**Limits.** Random Gaussian data has no structure (worst case for approximate indexes later,
irrelevant to brute-force cost). One machine, one BLAS thread. Laptop background load causes p95
spikes (dot at 100K × 128: p95 10.6 ms against a 5.2 ms mean). The batch size is fixed at 100.
