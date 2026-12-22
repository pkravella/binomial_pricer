# The race in the original kernel

The original kernel gives wrong prices on a T4, and different ones each time it runs.

## Cause

Each option's tree is shared by 128 threads that update one array in place. To compute `vals[j]`, a thread needs its neighbour's old `vals[j + 1]`, but the neighbour may have already overwritten it.

The GPU runs those 128 threads in four groups (warps) of 32. Threads in a group move together, so their reads line up. The groups can drift apart, which leaves the group boundaries exposed.

## Evidence

`race_check` prices the 100,000 benchmark options at 100 steps, 10 times per setting, and compares them with the double-precision CPU reference. It ran twice. Colab T4, 2026-12-21.

| Kernel | Max error in a run | Options off by more than $0.01 | Prices that changed since run 1 |
|---|---|---|---|
| Original, 32 threads (one group) | $0.0043 | 0 | 0 |
| Original, 128 threads (as written) | $0.09 to $0.35 | 5 to 15 | 2,947 to 3,171 |

Same code, same inputs: only the number of threads differs. With one group, the error is just rounding.

Most affected prices move by less than a cent, so spot checks like the notebook's single round trip can easily miss it.

## Fix

V0 reads from one buffer and writes to another. Its results were identical across 6 runs of the same 100,000 options, with a maximum error of $0.0041.

## V0's accuracy at higher step counts

| Steps | V0 max error |
|---|---|
| 100 | $0.0041 |
| 500 | $0.0183 |
| 1,000 | $0.0479 |

This isn't the race. V0 keeps the original `powf(u, k)`, which magnifies the rounding error in `u` as `k` grows. The 500 and 1,000 step figures use the 1,800 distinct options in the benchmark. V0 meets the $0.01 target at 100 steps only.
