# V5: reused buffers and overlapping copies

**What changed.** The kernels are the same as V3 (pricing) and V4 (implied vol). `GpuContext` changes what happens around them:

- It allocates GPU memory once instead of on every call.
- It copies through pinned memory, which the GPU can read directly and in the background.
- It splits the work into chunks and alternates between streams, so one chunk is copied while another is computed.

**What happened.** Pricing is 1.3 to 1.5x faster end to end. Implied vol gains only 6 to 7%, because its kernel already took about 90% of the time.

| End to end, 100 steps | Plain calls | V5: chunks of 25,000, 2 streams | Speedup |
|---|---|---|---|
| Price 100,000 | 1.788 ms | 1.194 ms | 1.50x |
| Price 1,000,000 | 15.71 ms | 11.51 ms | 1.36x |
| Solve 100,000 vols | 12.20 ms | 11.36 ms | 1.07x |
| Solve 1,000,000 vols | 119.7 ms | 113.1 ms | 1.06x |

Median of 10 runs, one batch. Creating the context isn't included, since it happens once. Copying to and from the pinned buffers is included.

Results match the plain calls exactly, for both pricing and implied vol.

## Do copies and compute really overlap?

Yes. In the Nsight Systems traces, 90 to 97% of copy time falls while a kernel is running. With one stream it's 0%.

| 1,000,000 items | Copy time during a kernel | Kernel running |
|---|---|---|
| Pricing, 1 stream, chunks of 25,000 | 0% | 63.5% of the time |
| Pricing, 2 streams, chunks of 25,000 | 97.1% | 98.5% |
| Pricing, 2 streams, chunks of 100,000 | 90.0% | 95.1% |
| Implied vol, 2 streams, chunks of 25,000 | 97.5% | 99.8% |

## Streams and chunk sizes

End-to-end medians in ms:

| | Plain, first / last | 25,000: 1 / 2 / 3 streams | 100,000: 1 / 2 / 3 streams |
|---|---|---|---|
| Price 100,000 | 1.788 / 1.785 | 1.812 / 1.194 / 1.199 | 1.393 / 1.419 / 1.410 |
| Price 1,000,000 | 15.71 / 15.79 | 16.73 / 11.51 / 11.31 | 14.58 / 11.64 / 11.32 |
| Solve 100,000 vols | 12.20 / 12.28 | 13.22 / 11.36 / 11.49 | 12.06 / 11.85 / 11.90 |
| Solve 1,000,000 vols | 119.7 / 121.9 | 135.6 / 113.1 / 113.1 | 121.2 / 114.5 / 115.0 |

- **Two streams are enough.** A third changed times by 3% or less, in either direction.
- **Small chunks need two streams.** With one stream, the GPU waits between chunks. Chunks of 25,000 were then slower than the plain calls in every case here, though pricing 100,000 was 8% faster in the second round.
- **100,000 items in one chunk can't overlap,** so that column shows the gain from reused, pinned buffers alone: 1.28x for pricing.

## What limits it now

With two streams the GPU has a kernel running 95% of the time or more, so faster copying can't add much.

There is one cost I can't explain. With two streams, one kernel usually starts before the previous one ends, and the GPU then spends longer on the same pricing work: 110.9 ms of kernel time against 92.0 ms with one stream (1,000,000 options, chunks of 100,000, 10 runs). For implied vol with the same chunks the difference is about 1%. Making the streams take turns on compute might win some of that back. That's untested.

## Reading the result files

- For runs with 2 or 3 streams, ignore `compute_ms`. It adds up each chunk's time from start to finish, including time shared with other chunks, so it can be larger than the end-to-end time.
- `context` is `null` for plain calls.

## Second round

The same batch run again after the traces:

| | Plain | 25,000, 2 streams | Speedup |
|---|---|---|---|
| Price 100,000 | 1.858 ms | 1.261 ms | 1.47x |
| Price 1,000,000 | 16.01 ms | 12.12 ms | 1.32x |
| Solve 100,000 vols | 12.84 ms | 11.97 ms | 1.07x |
| Solve 1,000,000 vols | 126.3 ms | 119.6 ms | 1.06x |
