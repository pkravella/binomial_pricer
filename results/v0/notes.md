# V0: the race-free baseline

One Colab session, 2026-12-21: Tesla T4, driver 580.82.07, CUDA 13.0, 2-thread Xeon at 2.00 GHz. 100,000 options, median of 10 runs after a one-second warm-up.

| Version | Steps | Compute | Options/sec (compute) | End to end | Max price error |
|---|---|---|---|---|---|
| Original (has the race) | 100 | 25.97 ms | 3.85 million | 27.03 ms | up to $0.35 |
| **V0** | 100 | 26.57 ms | **3.76 million** | 27.58 ms | $0.0041 |
| V0 | 500 | 364.2 ms | 275 thousand | 365.7 ms | $0.0183 |
| V0 | 1,000 | 1,207.5 ms | 82.8 thousand | 1,208.9 ms | $0.0479 |
| CPU baseline, 1 thread | 100 | 350.9 ms | 285 thousand | same | $0.0006 |
| CPU baseline, 2 threads | 100 | 242.2 ms | 413 thousand | same | $0.0006 |

Implied vol with 40-round bisection: 869.8 ms, or 115 thousand solves/sec.

Fixing the race costs about 2%. V0 is about 9x faster than the CPU baseline here, but this Colab machine has only one CPU core with two threads, and its single-thread timings ranged from 266 to 473 ms.

## What the profile shows

**The kernel is limited by arithmetic, not memory.** The GPU's cores are busy issuing instructions 78% of the time, and the multiply-add units are 70% busy. DRAM is at 0.03% of its limit. The GPU is also fully loaded: 99.7% occupancy.

**Most of that arithmetic is avoidable.** The counters work out to about 280 instruction slots per tree node, while the pricing step itself needs roughly ten operations. Two likely causes:

- Two `powf` calls at every node. Nsight Compute itself suggests moving repeated work into look-up tables.
- Idle threads. Every level uses 128 threads, but the tree shrinks from 100 nodes to 1, so about 60% of the thread slots have nothing to do.

**Copies barely matter.** Each run spends about 0.36 ms copying, against 27 ms in the kernel.

## A note on clock speed

Nsight Compute reports 61 ms for the same kernel because it holds the GPU at 585 MHz. The benchmark's 26.6 ms works out to about 1,340 MHz. That also matches the 61 ms launch in `results/environment.md`, which supports the guess that an idle GPU had dropped its clocks. Use Nsight Compute for percentages and counts, and `bench` for speed.

## Next

V1 replaces `powf` with a table of stock prices. If the reading above is right, instruction counts should fall sharply and the kernel should get much faster.
