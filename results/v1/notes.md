# V1: a price table instead of `powf`

**What the last profile showed.** V0 spent its time on arithmetic, and the likely cause was two `powf` calls at every node.

**What changed.** A tree with N steps only has 2N + 1 distinct stock prices. V1 computes each once, stores them in shared memory, and looks them up. Nothing else changed.

**What happened.** V1 is 4.3x faster than V0 at 100 steps, and more accurate.

| Steps | V0 | V1 | Speedup | V1 options/sec | V0 max error | V1 max error |
|---|---|---|---|---|---|---|
| 100 | 26.80 ms | 6.16 ms | 4.3x | 16.2 million | $0.0041 | $0.0005 |
| 500 | 367.6 ms | 87.6 ms | 4.2x | 1.14 million | $0.0183 | $0.0042 |
| 1,000 | 1,230.3 ms | 330.0 ms | 3.7x | 303 thousand | $0.0479 | $0.0074 |

Times are kernel only, 100,000 options, median of 10 runs. V0 was timed again next to V1, so its numbers differ by up to 2% from `results/v0`. End to end at 100 steps, V1 takes 7.30 ms against 27.86 ms.

The profile confirms the cause: instructions executed fell 4.5x, from 4.46 billion to 0.99 billion, in line with the 4.3x speedup.

The accuracy gain comes from computing each price directly from its exponent. V0 raised a rounded `u` to a large power, which magnified the rounding. V1 meets the $0.01 target at every step count.

**What limits V1 now.** Compute is still busy (73%), but the shared memory path is close behind at 80%. Main memory is almost unused.
