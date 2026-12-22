# V3: several tree levels per pass

**What the last profile showed.** V2 does the job with 5.8x fewer instructions than V1, but it waits on main memory: compute is 12% busy, the first-level cache hit rate is 6%, and 58% of memory bandwidth is in use. For every node it loads a value, loads a price and stores a value.

**What changes.** Each pass over the value array moves back K levels instead of one. The values in between stay in registers, so each pass loads and stores each value once. Prices come from one `expf` per column times K fixed factors, so there's no price table to load.

**Expected effect.** Memory traffic per node should fall by more than K times. If memory stops being the limit, V2's instruction count at V1's instruction rate gives about 1 ms at 100 steps, against 6.16 ms for V1. That's a rough best case. A bigger K means less traffic, but more registers and more wasted work at the edge of each pass, so K has to be tuned by measurement.
