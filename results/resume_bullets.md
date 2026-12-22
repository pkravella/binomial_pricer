# Resume bullets

Every number is from `results/summary.json`: Tesla T4, 100,000 options, 100-step trees. Speedups are kernel time against this project's own race-free baseline (pricing) or original solver (implied vol).

- Built a CUDA American option pricer that prices 117 million options/sec (kernel time) on a Tesla T4, 32x faster than its baseline, using Nsight profiles to cut instructions 37x and keep tree values in registers instead of main memory.
- Sped up GPU implied volatility solving 93x to 7.8 million solves/sec (kernel time) by combining the faster tree (21x) with a bracketed Newton search that cut trees per solve from 40 to 6.6 (another 4.5x).
- Found and fixed a race condition that mispriced options by up to $0.38, then checked GPU prices for 1,800 distinct contracts against a double-precision CPU reference to within $0.001.

## If asked

- **Including copies,** pricing is 79.6 million options/sec, 23x faster than the baseline.
- **On 1,000-step trees,** the pricing speedup is 9.0x, not 32x.
- **Against a CPU,** it's 167x, but that CPU is one Colab core, so don't lead with it.
