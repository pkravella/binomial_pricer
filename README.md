# GPU option pricer

Prices American options and solves for implied volatility on an NVIDIA GPU, using a binomial tree (CRR) in CUDA.

It started as a working but slow notebook with a hidden race condition. Each version here fixes one problem found by profiling, and keeps the measurements, including the version that got slower.

**On a Tesla T4, 100,000 options, 100-step trees:**

- **Pricing:** 117 million options/sec in the kernel, 32x faster than the race-free baseline. Including copies, 79.6 million/sec.
- **Implied vol:** 7.80 million solves/sec in the kernel, 93x faster than the original solver.
- **Accuracy:** every price in the benchmark is within $0.0007 of a double-precision CPU reference, with the stock at $575.

## Pricing

Kernel time for 100,000 options:

| Version | Change | 100 steps | vs V0 | 500 steps | 1,000 steps | Max error, 100 / 1,000 steps |
|---|---|---|---|---|---|---|
| Original | Starting point. **Has a race, so some prices are wrong** | 31.36 ms | | | | up to $0.38 |
| V0 | Race fixed | 27.55 ms | 1x | 386.3 ms | 1,326 ms | $0.0041 / $0.0479 |
| V1 | Price table instead of `powf` | 6.36 ms | 4.3x | 90.0 ms | 353.4 ms | $0.0005 / $0.0074 |
| V2 | One option per thread | 12.11 ms | 2.3x | 818.8 ms | 3,261 ms | $0.0005 / $0.0074 |
| **V3** | 32 tree levels per pass | **0.858 ms** | **32x** | **29.6 ms** | **147.0 ms** | $0.0007 / $0.0064 |

At 1,000 steps V3 is 9.0x faster than V0.

V5 keeps V3's kernel and speeds up everything around it, so compare it on end-to-end time:

| End to end | V0 | V3 | V5 | V5 vs V3 |
|---|---|---|---|---|
| 100 steps | 28.57 ms | 1.83 ms | **1.26 ms** | 1.46x |
| 500 steps | 387.6 ms | 30.6 ms | 30.9 ms | no gain |
| 1,000 steps | 1,328 ms | 148.1 ms | 149.9 ms | no gain |

On deeper trees the kernel takes nearly all the time, so there's nothing left for V5 to save.

## Implied vol

100,000 solves, 100 steps:

| Version | Change | Kernel | Speedup | End to end | Trees per solve |
|---|---|---|---|---|---|
| BisectV0 | Original solver | 1,195 ms | 1x | 1,196 ms | 40 |
| BisectBest | Same search, V3's tree | 57.5 ms | 21x | 58.8 ms | 40 |
| **V4** | Newton steps inside a bracket | **12.82 ms** | **93x** | 14.03 ms | 6.59 average, 10 at most |
| V5 | V4's kernel, faster copies | same kernel | | **13.47 ms** | same |

All 100,000 were solved, and each vol reproduces its input price to within $0.0023. Prices no vol can explain get a status such as `BelowRange` instead of a made-up number.

## Against a CPU

| 100,000 options, 100 steps | Median | Fastest to slowest run |
|---|---|---|
| CPU, 1 thread | 246.9 ms | 235.6 to 407.3 ms |
| CPU, 2 threads | 209.2 ms | 200.2 to 317.2 ms |
| V5, end to end | 1.26 ms | 1.251 to 1.295 ms |

That's 167x faster than the CPU's better median, or 159x faster than its single best run. Don't read much into it: Colab gives one 2 GHz Xeon core with two threads, and the CPU timings are noisy. A desktop CPU with more cores would close much of the gap. The CPU code is optimized and vectorized, not a slow stand-in.

## On an H100

1,000,000 options, 100 steps, the same batch size on both cards:

| | T4 | H100 NVL | H100 vs T4 |
|---|---|---|---|
| Pricing, kernel (V3) | 96.7M/s | **723M/s** | 7.5x |
| Pricing, end to end (V5) | 71.8M/s | **547M/s** | 7.6x |
| Implied vol, kernel (V4) | 7.7M/s | **68.2M/s** | 8.8x |
| Implied vol, end to end (V5) | 7.7M/s | **62.2M/s** | 8.1x |

- **The speedups carry over.** V3's kernel is 39x faster than V0's here, and V4's is 67x faster than the original solver's.
- **Copies matter more.** The kernel is so quick that V3 drops from 723 to 317 million options/sec once copies and GPU memory allocation are counted. V5 gets that back up to 547 million, 1.72x faster than V3 end to end.
- **Different settings win.** Tuning picked 16 levels per pass, chunks of 100,000 and three streams. At 1,000 steps, 32 levels was still about 8% faster. [Tuning results](results/h100-nvl/tuning.txt)
- **Against its own CPU.** V5 is about 1,050x faster than one thread of the pod's AMD EPYC 9454, and about 470x faster than two. The CPU has 48 cores, so using all of them would close much of the gap.
- **No profile.** The profiler didn't work on the rented machine, so there are no Nsight numbers.

This was one run on a rented Runpod machine with driver 595.112.13 and CUDA 12.4. The numbers are in [results/h100-nvl/summary.json](results/h100-nvl/summary.json).

## What the profiler showed

These are from the T4.

| Nsight Compute, 100 steps | V0 | V1 | V2 | V3 | V4 (implied vol) |
|---|---|---|---|---|---|
| Instructions executed | 4,461 million | 986 million | 170 million | 120 million | 1,151 million |
| Compute units busy | 79% | 73% | 12% | 75% | 56% |
| Main memory bandwidth used | 0.03% | 0.1% | 58% | 13% | 3% |
| First-level cache hit rate | 90% | 91% | 6% | 29% | 68% |

- **The race.** 128 threads updated one array in place, so some read a neighbour's value after it had been overwritten. Over 10 runs, 5 to 14 options were off by more than a cent each time, and about 3,000 prices changed between runs. [Evidence](results/race.md)
- **V0 → V1.** Compute was busy and memory idle. Two `powf` calls per node were the cause. A tree with N steps has only 2N + 1 distinct stock prices, so a small table replaces them. [Notes](results/v1/notes.md)
- **V1 → V2, slower.** Giving each option its own thread cut instructions 5.8x, but the arrays moved from fast on-chip memory to main memory, and the compute units sat waiting. [Notes](results/v2/notes.md)
- **V2 → V3.** Each pass now moves back 32 levels with the values held in registers, so each value is loaded and stored far less often. Compute is busy again. [Notes](results/v3/notes.md)
- **V4.** 6.59 trees per solve instead of 40. That's 6.1x fewer trees than BisectBest but only 2.9x fewer GPU cycles. Threads that finish early wait for their group (22 of 32 are active on average), and V4 needs more registers, so fewer threads fit and the compute units are less busy (56% against 80%). It's 4.5x faster in elapsed time, probably because bisection runs at lower clocks under the card's power limit, but I didn't record clocks. [Notes](results/v4/notes.md)
- **V5.** Buffers are allocated once, and two streams let one chunk copy while another computes. On 1,000,000 options, 97.5% of copy time overlaps a kernel, against 0% with one stream. [Notes](results/v5/notes.md)

## How it was measured

This covers the T4 numbers. The H100 run used the same benchmarks with 1,000,000 options.

- One Colab session: Tesla T4, driver 580.82.07, CUDA 13.0, Intel Xeon at 2.00 GHz with 2 threads.
- Median of 10 runs after a one-second warm-up. Kernel time is the kernel alone. End to end also covers copies and, for every version but V5, allocating GPU memory. V5 allocates once, up front.
- V5 uses chunks of 25,000 and two streams.
- Max error covers the 1,800 distinct options in the benchmark. The implied vol benchmark has 1,391 distinct ones.
- Times drift as the card heats up. V0 took 27.55 ms early in the pricing run and 31.74 ms at the end of it, about 15% slower. The original was timed near the end, so compare its 31.36 ms with 31.74 ms.
- Every T4 number on this page comes from, or is worked out from, [results/summary.json](results/summary.json). The `results/v*` folders are from earlier sessions, so their numbers differ a little.

## Run it

**On Colab:** open [the notebook](https://colab.research.google.com/github/pkravella/binomial_pricer/blob/main/notebooks/colab_t4.ipynb), pick a T4 and run all cells. It repeats every test, benchmark and profile.

**On a Linux machine with CUDA:**

```bash
cmake -B build && cmake --build build -j2
ctest --test-dir build
build/bench --mode price --version v3
build/bench --mode iv --version v4 --context --chunk 25000 --streams 2
```

It builds for the T4's architecture by default. For other GPUs, use the script below. Without CUDA, such as on a Mac, only the CPU code and tests are built.

**On another GPU, such as a rented H100:**

```bash
tools/run_on_gpu.sh
```

It builds for whichever GPU it finds and picks the fastest level count for V3 and chunk size for V5. Then it runs every test and benchmark on 1,000,000 options and saves the results in `results/<gpu>/`. The T4 numbers above aren't touched. If the machine blocks profiling, it skips that part. An H100 needs CUDA 11.8 or later.

On Runpod, start from an image with the CUDA compiler, such as the official PyTorch 2.4 template (CUDA 12.4). That image doesn't come with CMake, and CUDA isn't on the path over SSH, so run this first:

```bash
pip install "cmake<4" && export PATH=/usr/local/cuda/bin:$PATH
```

The whole script took 6.5 minutes on an H100 NVL. Copy the results folder off the pod, then terminate it, because a stopped pod can still charge for storage.

## Code

| Path | What's there |
|---|---|
| `src/kernels/` | One file per pricing version, plus the implied vol kernels |
| `src/gpu_pricer.*`, `src/gpu_context.*` | The plain calls, and V5's reused buffers and streams |
| `src/cpu_pricer.*` | Double-precision reference and the fast CPU baseline |
| `src/bench.cu` | Benchmark program |
| `tools/` | Profiling scripts, the full final run, and tuning for other GPUs |
| `binomial_options_pricer.ipynb`, `pricing_cpu.py` | The original notebook and a readable Python version |

## Limitations

- No dividends yet.
- Supports 100, 500 and 1,000 steps, set at compile time.
- V0 misses the $0.01 accuracy target at 500 and 1,000 steps, because it keeps the original's `powf` math. Later versions meet it at all three on the benchmark options.
- Rounding grows with the stock price and step count, because the GPU code is single precision. On a wider mix with 1,000 steps (vols from 3% to 300%), V3 is up to $0.07 off and V4's vols reprice to within $0.03. With the stock at $6,000, V4's reprice to within $0.57. V4 still reports these as solved.
- Only V3 to V5 return NaN for NaN inputs and handle very high vols on deep trees. V0 to V2 don't.
- The benchmark is a synthetic mix of 1,800 distinct options, repeated. Real quotes would vary more, which could mean more waiting inside V4's thread groups.
- V5's gain depends on the work. Pricing 1,000,000 options is 1.23x faster, and implied vol gains 7% or less.
- With two streams, the GPU spends more kernel time on the same pricing work than with one. I haven't found out why.
