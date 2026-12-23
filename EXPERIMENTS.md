# VectorForge experiments

Every retrieval feature is measured when it is built. Each entry gives the question, the setup,
the command to reproduce it, the result, and what it shows. Scripts are in `benchmarks/`, raw
numbers in `benchmarks/results/`, plots in `benchmarks/plots/`.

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
