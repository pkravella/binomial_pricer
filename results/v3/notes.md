# V3: several tree levels per pass

**What the last profile showed.** V2 does the job with 5.8x fewer instructions than V1, but it waits on main memory: compute is 12% busy, the first-level cache hit rate is 6%, and 58% of memory bandwidth is in use. For every node it loads a value, loads a price and stores a value.

**What changes.** Each pass over the value array moves back K levels instead of one. The values in between stay in registers, so each pass loads and stores each value once. Prices come from one `expf` per column times K fixed factors, so there's no price table to load.

**Expected effect.** Memory traffic per node should fall by more than K times. If memory stops being the limit, V2's instruction count at V1's instruction rate gives about 1 ms at 100 steps, against 6.16 ms for V1. That's a rough best case. A bigger K means less traffic, but more registers and more wasted work at the edge of each pass, so K has to be tuned by measurement.

Everything above was written before the code, as the prediction to test.

**What happened.** V3 is the fastest version at every step count.

| Steps | V0 | V1 | V3 | V3 vs V1 | V3 vs V0 | V3 options/sec | V3 max error |
|---|---|---|---|---|---|---|---|
| 100 | 27.20 ms | 6.31 ms | 0.863 ms | 7.3x | 31.5x | 116 million | $0.0007 |
| 500 | 375.8 ms | 90.2 ms | 28.2 ms | 3.2x | 13.3x | 3.55 million | $0.0042 |
| 1,000 | 1,270.1 ms | 338.4 ms | 114.8 ms | 2.9x | 11.1x | 871 thousand | $0.0064 |

Times are kernel only, 100,000 options, median of 10 runs. V0 and V1 were timed again in the same batch, so they differ by a few percent from their own folders. Max error is over 100,000 options at 100 steps and 1,800 options at the other two. End to end at 100 steps, V3 takes 1.85 ms, against 7.32 ms for V1 and 28.26 ms for V0.

**Choosing K.** Kernel time in ms, from an earlier run in the same session:

| Levels per pass | 100 steps | 500 steps | 1,000 steps |
|---|---|---|---|
| 8 | 2.289 | 60.9 | 248.0 |
| 12 | 1.536 | 46.0 | 187.5 |
| 16 | 1.159 | 35.5 | 150.0 |
| 24 | 0.882 | 30.0 | 122.3 |
| **32** | **0.829** | **26.9** | **108.9** |
| 50 | 0.970 | 28.8 | 115.9 |

The same K = 32 code was 4 to 5% slower in the final batch than in this sweep, so treat gaps that small as noise. To repeat it, build with `-DCMAKE_CUDA_FLAGS=-DV3_LEVELS=<K>`.

**Why it worked.**

| At 100 steps | V1 | V2 | V3 |
|---|---|---|---|
| Instructions executed | 986 million | 170 million | 119 million |
| Compute units busy | 73% | 12% | 75% |
| Main memory bandwidth used | 0.1% | 58% | 13% |
| Registers per thread | 26 | 117 | 117 |

The memory wait is gone. Bandwidth use times cycles gives roughly 35x less main memory traffic than V2, so the compute units are busy again. Instructions also fell 30%. Some of that comes from simpler arithmetic per node: the discount is folded into the two weights, and exercise value is one multiply-add. So V3's gain is mostly memory, but not only memory.

**Why the gain shrinks on bigger trees.** V1 gets more efficient as trees grow, because fewer of its 128 threads sit idle. V3 also slows a little more than its node count predicts: 133x the time for 99x the nodes from 100 to 1,000 steps. Its value array is bigger there, so memory is a likely cause, but only the 100-step run was profiled.

**What limits V3 now.** Arithmetic, mainly multiply-adds. At 100 steps, more than half the end-to-end time is now outside the kernel: copies, allocation and setup.
