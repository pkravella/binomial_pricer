#include "gpu_pricer.h"

#include <chrono>
#include <stdexcept>

#include "cuda_util.h"
#include "gpu_launch.h"
#include "kernels/iv.cuh"
#include "kernels/original.cuh"
#include "kernels/v0.cuh"
#include "kernels/v1.cuh"
#include "kernels/v2.cuh"
#include "kernels/v3.cuh"

namespace {

// Block size for kernels that give each option its own thread.
constexpr int kThreadsPerBlock = 256;

int blocks_for(int n) { return (n + kThreadsPerBlock - 1) / kThreadsPerBlock; }

// Copies the inputs over, times the kernel launch on its own, copies results back.
template <typename In, typename Out, typename Launch>
Timing run_batch(const In* in, Out* out, int n, Launch launch) {
  if (n == 0) return {0, 0};
  const auto start = std::chrono::steady_clock::now();
  Timing timing{};
  {
    DeviceBuffer<In> device_in(n);
    DeviceBuffer<Out> device_out(n);
    GpuEvent before, after;
    device_in.copy_from(in);
    before.record();
    launch(device_in.get(), device_out.get(), n, 0);
    check_cuda(cudaGetLastError(), "kernel launch");
    after.record();
    after.wait();
    timing.compute_ms = after.ms_since(before);
    device_out.copy_to(out);
  }
  timing.end_to_end_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
          .count();
  return timing;
}

template <int STEPS>
Launch<Option, float> price_launch(PriceVersion v) {
  switch (v) {
    case PriceVersion::V0:
      return [](const Option* in, float* out, int n, cudaStream_t stream) {
        price_v0_kernel<STEPS><<<n, 128, 0, stream>>>(in, out);
      };
    case PriceVersion::V1:
      return [](const Option* in, float* out, int n, cudaStream_t stream) {
        price_v1_kernel<STEPS><<<n, 128, 0, stream>>>(in, out);
      };
    case PriceVersion::V2:
      return [](const Option* in, float* out, int n, cudaStream_t stream) {
        price_v2_kernel<STEPS><<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(in, out, n);
      };
    case PriceVersion::V3:
      return [](const Option* in, float* out, int n, cudaStream_t stream) {
        price_v3_kernel<STEPS><<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(in, out, n);
      };
    default:
      throw std::invalid_argument("unsupported pricing version");
  }
}

template <int STEPS>
Launch<IvQuery, IvResult> iv_launch(IvVersion v) {
  switch (v) {
    case IvVersion::BisectV0:
      return [](const IvQuery* in, IvResult* out, int n, cudaStream_t stream) {
        iv_bisect_kernel<STEPS, false><<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(in, out, n);
      };
    case IvVersion::BisectBest:
      return [](const IvQuery* in, IvResult* out, int n, cudaStream_t stream) {
        iv_bisect_kernel<STEPS, true><<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(in, out, n);
      };
    case IvVersion::V4:
      return [](const IvQuery* in, IvResult* out, int n, cudaStream_t stream) {
        iv_v4_kernel<STEPS><<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(in, out, n);
      };
    default:
      throw std::invalid_argument("unsupported IV version");
  }
}

}  // namespace

void check_count(int n) {
  if (n < 0) throw std::invalid_argument("n must not be negative");
}

Launch<Option, float> find_price_launch(PriceVersion v, int steps) {
  if (v == PriceVersion::Original) {
    if (steps != kOriginalSteps) {
      throw std::invalid_argument("the original kernel only supports 100 steps");
    }
    return [](const Option* in, float* out, int n, cudaStream_t stream) {
      price_original_kernel<<<n, 128, 0, stream>>>(in, out, n);
    };
  }
  switch (steps) {
    case 100: return price_launch<100>(v);
    case 500: return price_launch<500>(v);
    case 1000: return price_launch<1000>(v);
  }
  throw std::invalid_argument("steps must be 100, 500 or 1000");
}

Launch<IvQuery, IvResult> find_iv_launch(IvVersion v, int steps) {
  switch (steps) {
    case 100: return iv_launch<100>(v);
    case 500: return iv_launch<500>(v);
    case 1000: return iv_launch<1000>(v);
  }
  throw std::invalid_argument("steps must be 100, 500 or 1000");
}

Timing price_batch(PriceVersion v, const Option* in, float* out, int n, int steps) {
  check_count(n);
  return run_batch(in, out, n, find_price_launch(v, steps));
}

Timing solve_iv_batch(IvVersion v, const IvQuery* in, IvResult* out, int n, int steps) {
  check_count(n);
  return run_batch(in, out, n, find_iv_launch(v, steps));
}
