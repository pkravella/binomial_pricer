# Colab environment and profiler support

Checked 2026-12-21 with `tools/check_nsight.sh`, running the original `option_pricer.cu`.

## Machine

| | |
|---|---|
| GPU | Tesla T4, 15,360 MiB |
| Driver | 580.82.07 |
| CUDA compiler | 13.0.88 |
| CPU | Intel Xeon 2.00 GHz, 1 core / 2 threads |

## Profilers

Both tools were already installed.

| Check | Works? | Notes |
|---|---|---|
| Nsight Systems 2025.3.1, CUDA trace | Yes | Kernel summary report also works |
| Nsight Systems, GPU metrics sampling | Yes | Needs `--gpu-metrics-devices`; the older `--gpu-metrics-device` is deprecated but ran |
| Nsight Systems, CPU sampling | No | `perf_event_open` is unavailable: "CPU Profiling Environment (process-tree): Fail" |
| Nsight Compute 2025.3.1, `basic` metrics | Yes | Hardware counters returned real values, with no permission error |

The Nsight Compute run profiled the program's first kernel launch, which solves a single option. Its 3.1% occupancy says nothing about the full workload. Later profiles need to target a measured benchmark launch.

## What the trace says about the original benchmark

From the traced run (kernel times from Nsight Systems, the rest printed by the program):

| | Time |
|---|---|
| Pricing, reported as "GPU kernel time" | 31.66 ms |
| Pricing, reported as end to end | 62.73 ms |
| Slowest pricing kernel launch | 60.88 ms |

- The end-to-end run is slower because its kernel took about twice as long, not because of copies. Everything outside the kernel took about 2 ms.
- That launch comes after many seconds of CPU-only work. GPU clocks dropping while idle would explain it, but this hasn't been tested.
- CPU timings are noisy. The estimated CPU time for the IV benchmark was 851 s in one run and 536 s in the next.

## Effect on the plan

- `ncu` works, so no rented GPU is needed.
- Warm up the GPU right before every measured series, not once per program.
- Reusing buffers and overlapping copies (V5) has only about 2 ms to win back on the original pricing kernel. It matters more as the kernel gets faster.
