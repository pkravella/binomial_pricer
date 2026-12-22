#pragma once

#include <memory>
#include <vector>

#include "gpu_pricer.h"

// Prices or solves in chunks, reusing buffers allocated once. With two or more
// streams, one chunk can be copied while another is being computed. Results are
// identical to price_batch and solve_iv_batch.
//
// Not thread-safe. compute_ms is the sum over chunks, so with overlapping streams
// it can exceed end_to_end_ms.
class GpuContext {
 public:
  GpuContext(int chunk_size, int num_streams);
  ~GpuContext();
  GpuContext(const GpuContext&) = delete;
  GpuContext& operator=(const GpuContext&) = delete;

  Timing price(PriceVersion v, const Option* in, float* out, int n, int steps);
  Timing solve_iv(IvVersion v, const IvQuery* in, IvResult* out, int n, int steps);

 private:
  struct Stream;

  template <typename In, typename Out, typename Launch>
  Timing run(const In* in, Out* out, int n, Launch launch);

  int chunk_size_;
  std::vector<std::unique_ptr<Stream>> streams_;
};
