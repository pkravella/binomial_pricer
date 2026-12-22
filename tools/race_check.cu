// Looks for wrong prices from the race in the original kernel.
//
// The original uses 128 threads per option, which the GPU runs as four groups
// (warps) of 32 that can drift apart. With 32 threads there's one group and the
// neighbour reads line up, so that run shows the kernel's plain rounding error.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include "cpu_pricer.h"
#include "cuda_util.h"
#include "kernels/original.cuh"
#include "workload.h"

int main() {
  constexpr int kOptions = 100000;
  constexpr int kRuns = 10;
  const int cpu_threads = std::max(1u, std::thread::hardware_concurrency());
  const auto options = make_price_workload(kOptions);
  std::vector<double> reference(kOptions);
  price_reference_batch(options.data(), reference.data(), kOptions, kOriginalSteps, cpu_threads);

  DeviceBuffer<Option> device_in(kOptions);
  DeviceBuffer<float> device_out(kOptions);
  device_in.copy_from(options.data());

  std::printf("%8s %4s %12s %10s %18s\n", "threads", "run", "max error $", "off > 1c",
              "changed since run 1");
  for (int block : {32, 128}) {
    std::vector<float> first, prices(kOptions);
    for (int run = 1; run <= kRuns; ++run) {
      price_original_kernel<<<kOptions, block>>>(device_in.get(), device_out.get(), kOptions);
      check_cuda(cudaGetLastError(), "kernel launch");
      device_out.copy_to(prices.data());
      if (run == 1) first = prices;
      double worst = 0;
      int wrong = 0, changed = 0;
      for (int i = 0; i < kOptions; ++i) {
        const double error = std::fabs(prices[i] - reference[i]);
        worst = std::max(worst, error);
        wrong += !(error <= 0.01);
        changed += prices[i] != first[i];
      }
      std::printf("%8d %4d %12.6f %10d %18d\n", block, run, worst, wrong, changed);
    }
  }
}
