# V2: one option per thread

**What the last profile showed.** V0 and V1 give each option 128 threads that sync at every level, and about 60% of those thread slots have no node to work on.

**What changed.** Each thread prices a whole option by itself, with its own copy of the arrays. No syncing and no idle threads.

**What happened.** V2 is slower than V1: 2x at 100 steps and about 10x at 1,000.

| Steps | V1 | V2 | V2 options/sec |
|---|---|---|---|
| 100 | 6.16 ms | 12.11 ms | 8.26 million |
| 500 | 87.6 ms | 820.0 ms | 122 thousand |
| 1,000 | 330.0 ms | 3,266.9 ms | 30.6 thousand |

Same accuracy as V1. Times are kernel only, 100,000 options, median of 10 runs.

**Why.** The theory about wasted work was right, but the arrays ended up in the wrong place.

| At 100 steps | V1 | V2 |
|---|---|---|
| Instructions executed | 986 million | 170 million |
| Compute units busy | 73% | 12% |
| First-level cache hit rate | 91% | 6% |
| Main memory bandwidth used | 0.1% | 58% |

V2 does the job with 5.8x fewer instructions. But each thread's private arrays are too big for registers, so they live in main memory, and with thousands of threads running at once almost nothing stays in cache. The compute units spend most of their time waiting. V1's arrays sit in fast on-chip shared memory. Larger trees need larger arrays, which is why V2 falls further behind.

This also corrects an earlier guess in the project: the original IV solver, which uses one thread per option, looked faster per tree than the pricing kernel, and that seemed to show syncing was the main cost. Syncing wasn't the main problem. `powf` was.

**Next.** V2's low instruction count is worth keeping if the memory traffic can be cut. At V1's instruction rate, V2's work would take about 1 ms. V3 should process several tree levels per pass, holding the working values in registers, so each value is loaded and stored far less often.
