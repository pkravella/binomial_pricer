#pragma once

#include "option.h"

enum class PriceVersion { Original, V0, V1, V2, V3 };
enum class IvVersion { BisectV0, BisectBest, V4 };

struct Timing {
  double compute_ms;     // kernel execution only
  double end_to_end_ms;  // the whole call, including allocation and copies
};

// Supports 100, 500 and 1,000 steps (Original: 100 only). Throws
// std::invalid_argument for anything unsupported and std::runtime_error if a
// CUDA call fails.
Timing price_batch(PriceVersion v, const Option* in, float* out, int n, int steps);
Timing solve_iv_batch(IvVersion v, const IvQuery* in, IvResult* out, int n, int steps);
