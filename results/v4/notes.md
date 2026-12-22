# V4: a faster implied vol solver

**What changed.** Two things, measured separately:

- **BisectBest** keeps the notebook's 40 rounds of bisection but prices with the V3 tree.
- **V4** also replaces the search. It keeps a bracket around the answer and takes Newton steps inside it, falling back to bisection when a step leaves the bracket or the last one didn't halve the error.

**What happened.** V4 is 79x faster than the original solver.

| 100,000 solves, 100 steps | Kernel time | Solves/sec | Speedup | Trees per solve |
|---|---|---|---|---|
| BisectV0 | 866.2 ms | 115 thousand | 1x | 40 |
| BisectBest | 43.5 ms | 2.30 million | 19.9x | 40 |
| V4 | 10.94 ms | 9.14 million | 79x | 6.59 on average, 10 at most |

Median of 10 runs. End to end, V4 takes 12.17 ms against 867.9 ms, or 71x.

So 19.9x comes from the tree and another 4.0x from the search.

**Accuracy.** All 100,000 were solved. Repriced with the double-precision reference, the worst is $0.0022 from its input price, against a limit of $0.01.

| Other checks | Queries | Worst repricing error | Trees: average | Trees: most |
|---|---|---|---|---|
| 500 steps | 1,800 | $0.0030 | 6.50 | 11 |
| 1,000 steps | 1,800 | $0.0056 | 6.50 | 16 |
| Wide mix: vol 3% to 300%, 1 day to 2 years, strikes 300 to 1,000, rates -1% to 4.5% | 371 | $0.0047 | 6.53 | 18 |

**Unsolvable prices.** V4 returns a status and a NaN vol instead of a number near a search limit: `BelowRange`, `AboveRange`, `NotConverged` or `InvalidInput`. The two bisection versions still always report `Solved`.

## Fixing the slow cases

The first draft averaged 6.84 trees but needed up to 21. That matters on a GPU, because 32 threads run together and wait for the slowest one.

The slow cases were deep in-the-money puts close to early exercise. Newton steps use Black-Scholes vega, and there the American price really moves only about half as fast. Every step fell short, then bisection took over with a wide bracket.

V4 now also measures the slope between its last two trees and uses it when it's smaller than vega. On 20,000 benchmark queries, run on the CPU:

| | Average trees | Average for the slowest of 32 | Most |
|---|---|---|---|
| Vega only | 6.84 | 11.40 | 21 |
| Vega or measured slope | 6.59 | 8.55 | 10 |

## What limits V4 now

| | BisectV0 | BisectBest | V4 |
|---|---|---|---|
| Instructions executed | 66.8 billion | 4.84 billion | 1.14 billion |
| Compute units busy | 80% | 80% | 55% |
| Threads active per group of 32 | 32 | 32 | 22 |
| Registers per thread | 46 | 126 | 168 |
| Occupancy | 88% | 47% | 22% |

V4 prices 6.1x fewer trees than BisectBest but finishes in only 2.9x fewer GPU cycles (14.8 million against 42.9 million). Two things cost about the same:

- **Idle threads.** Threads that finish early wait for the rest of their group, so instructions fall 4.2x, not 6.1x.
- **Less busy compute units.** 55% against 80%. V4 needs more registers per thread, so fewer threads fit on the GPU at once.

In the benchmark V4 is 4.0x faster, not 2.9x. The likely reason is clock speed: the bisection kernels work the card harder, so it slows down more to stay within its power limit. I didn't record clocks, so that's a guess. The speedups in this file are real elapsed times.

**Tried, no clear gain.** The low occupancy looked fixable, so I tried smaller blocks and compiling the tree once instead of inlining it at three call sites. V4 took 11.95 ms unchanged and 11.3 to 12.9 ms across the five variants. The best is about 5% faster, which is within the drift below, so the code stays as it was.

**Later fix.** On 500 and 1,000-step trees, V4 as measured here gave up on some solvable prices, because rounding in the tree was bigger than its fixed $0.002 tolerance. It now returns the closest vol it found when rounding explains the gap. The benchmark queries aren't affected.

Sorting queries so that similar ones share a group could cut the idle time. That's untested.

## Timing drift

Times rise as the card warms up and reaches its power limit. Two more rounds run back to back at 63 to 72 °C:

| | BisectV0 | BisectBest | V4 | V4 vs BisectV0 |
|---|---|---|---|---|
| Main result | 866.2 ms | 43.5 ms | 10.94 ms | 79x |
| Round 1 | 912.4 ms | 45.2 ms | 11.13 ms | 82x |
| Round 2 | 941.8 ms | 46.7 ms | 11.44 ms | 82x |

Absolute times moved by up to 9%, but the ratios held. Only compare times from the same batch.
