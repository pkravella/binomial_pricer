# GPU option pricer

Prices American options and solves for implied volatility on an NVIDIA GPU, using a binomial tree (CRR) in CUDA.

It started as a working but slow notebook with a hidden race condition. Each version here fixes one problem found by profiling, and keeps the measurements, including the version that got slower.

**On a Tesla T4, 100,000 options, 100-step trees:**

- **Pricing:** 113 million options/sec in the kernel, 32x faster than the race-free baseline. Including copies, 76.9 million/sec.
- **Implied vol:** 8.19 million solves/sec in the kernel, 89x faster than the original solver.
- **Accuracy:** every price within $0.0007 of a double-precision CPU reference, with the stock at $575.

## Pricing

Kernel time for 100,000 options:

| Version | Change | 100 steps | vs V0 | 500 steps | 1,000 steps | Max error, 100 / 1,000 steps |
|---|---|---|---|---|---|---|
| Original | Starting point. **Has a race, so some prices are wrong** | 30.25 ms | | | | up to $0.28 |
| V0 | Race fixed | 28.50 ms | 1x | 397.7 ms | 1,368 ms | $0.0041 / $0.0479 |
| V1 | Price table instead of `powf` | 6.36 ms | 4.5x | 92.6 ms | 371.0 ms | $0.0005 / $0.0074 |
| V2 | One option per thread | 12.19 ms | 2.3x | 818.4 ms | 3,273 ms | $0.0005 / $0.0074 |
| **V3** | 32 tree levels per pass | **0.884 ms** | **32x** | **31.3 ms** | **140.5 ms** | $0.0007 / $0.0064 |

At 1,000 steps V3 is 9.7x faster than V0.

V5 keeps V3's kernel and speeds up everything around it, so compare it on end-to-end time:

| End to end | V0 | V3 | V5 | V5 vs V3 |
|---|---|---|---|---|
| 100 steps | 29.50 ms | 1.84 ms | **1.30 ms** | 1.42x |
| 500 steps | 399.1 ms | 32.5 ms | 32.6 ms | no gain |
| 1,000 steps | 1,369 ms | 141.6 ms | 141.7 ms | no gain |

On deeper trees the kernel takes nearly all the time, so there's nothing left for V5 to save.

## Implied vol

100,000 solves, 100 steps:

| Version | Change | Kernel | Speedup | End to end | Trees per solve |
|---|---|---|---|---|---|
| BisectV0 | Original solver | 1,084 ms | 1x | 1,085 ms | 40 |
| BisectBest | Same search, V3's tree | 52.9 ms | 20x | 54.2 ms | 40 |
| **V4** | Newton steps inside a bracket | **12.20 ms** | **89x** | 13.49 ms | 6.59 average, 10 at most |
| V5 | V4's kernel, faster copies | same kernel | | **12.85 ms** | same |

All 100,000 were solved, and each vol reproduces its input price to within $0.0023. Prices no vol can explain get a status such as `BelowRange` instead of a made-up number.

## Against a CPU

| 100,000 options, 100 steps | Median | Fastest to slowest run |
|---|---|---|
| CPU, 1 thread | 246.6 ms | 241.5 to 255.8 ms |
| CPU, 2 threads | 340.3 ms | 205.5 to 401.3 ms |
| V5, end to end | 1.30 ms | 1.296 to 1.310 ms |

That's 190x faster than the CPU's better median, or 158x faster than its single best run. Don't read much into it: Colab gives one 2 GHz Xeon core with two threads, and the two-thread timings were too noisy to show any benefit. A desktop CPU with more cores would close much of the gap. The CPU code is optimized and vectorized, not a slow stand-in.

## What the profiler showed

| Nsight Compute, 100 steps | V0 | V1 | V2 | V3 | V4 (implied vol) |
|---|---|---|---|---|---|
| Instructions executed | 4,461 million | 986 million | 170 million | 119 million | 1,144 million |
| Compute units busy | 78% | 73% | 12% | 75% | 56% |
| Main memory bandwidth used | 0.03% | 0.1% | 58% | 13% | 4% |
| First-level cache hit rate | 90% | 91% | 6% | 32% | 68% |

- **The race.** 128 threads updated one array in place, so some read a neighbour's value after it had been overwritten. Over 10 runs, 5 to 13 options were off by more than a cent each time, and about 3,000 prices changed between runs. [Evidence](results/race.md)
- **V0 → V1.** Compute was busy and memory idle. Two `powf` calls per node were the cause. A tree with N steps has only 2N + 1 distinct stock prices, so a small table replaces them. [Notes](results/v1/notes.md)
- **V1 → V2, slower.** Giving each option its own thread cut instructions 5.8x, but the arrays moved from fast on-chip memory to main memory, and the compute units sat waiting. [Notes](results/v2/notes.md)
- **V2 → V3.** Each pass now moves back 32 levels with the values held in registers, so each value is loaded and stored far less often. Compute is busy again. [Notes](results/v3/notes.md)
- **V4.** 6.59 trees per solve instead of 40. What limits it now is threads that finish early and wait for the rest of their group: on average 22 of 32 are active. [Notes](results/v4/notes.md)
- **V5.** Buffers are allocated once, and two streams let one chunk copy while another computes. On 1,000,000 options, 97.5% of copy time overlaps a kernel, against 0% with one stream. [Notes](results/v5/notes.md)

## How it was measured

- One Colab session: Tesla T4, driver 580.82.07, CUDA 13.0, Intel Xeon at 2.00 GHz with 2 threads.
- Median of 10 runs after a one-second warm-up. Kernel time is the kernel alone. End to end also covers copies and, for every version but V5, allocating GPU memory. V5 allocates once, up front.
- V5 uses chunks of 25,000 and two streams.
- Max error covers all 100,000 options at 100 steps, and 1,800 distinct ones at 500 and 1,000.
- Times drift as the card heats up. V0 took 28.50 ms early in the pricing run and 30.61 ms at the end of it, about 7% slower. The original was timed near the end, so compare its 30.25 ms with 30.61 ms.
- Every number on this page comes from, or is worked out from, [results/summary.json](results/summary.json). The `results/v*` folders are from earlier sessions, so their numbers differ a little.

## Run it

**On Colab:** open [the notebook](https://colab.research.google.com/github/pkravella/binomial_pricer/blob/gpu-performance/notebooks/colab_t4.ipynb), pick a T4 and run all cells. It repeats every test, benchmark and profile.

**On a Linux machine with CUDA:**

```bash
cmake -B build && cmake --build build -j2
ctest --test-dir build
build/bench --mode price --version v3
build/bench --mode iv --version v4 --context --chunk 25000 --streams 2
```

It builds for the T4's architecture by default. For other GPUs, pass `-DCMAKE_CUDA_ARCHITECTURES=native` (needs CMake 3.24 or later). Without CUDA, such as on a Mac, only the CPU code and tests are built.

## Code

| Path | What's there |
|---|---|
| `src/kernels/` | One file per pricing version, plus the implied vol kernels |
| `src/gpu_pricer.*`, `src/gpu_context.*` | The plain calls, and V5's reused buffers and streams |
| `src/cpu_pricer.*` | Double-precision reference and the fast CPU baseline |
| `src/bench.cu` | Benchmark program |
| `tools/` | Profiling scripts and the full final run |
| `binomial_options_pricer.ipynb`, `pricing_cpu.py` | The original notebook and a readable Python version |

## Limitations

- No dividends yet.
- Supports 100, 500 and 1,000 steps, set at compile time.
- V0 misses the $0.01 accuracy target at 500 and 1,000 steps, because it keeps the original's `powf` math. Later versions meet it at all three.
- The benchmark is a synthetic mix of 1,800 distinct options, repeated. Real quotes would vary more, which could mean more waiting inside V4's thread groups.
- V5's gain depends on the work. Pricing 1,000,000 options is 1.22x faster, and implied vol gains 5% or less.
- With two streams, the GPU spends more kernel time on the same pricing work than with one. I haven't found out why.
