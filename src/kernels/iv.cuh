#pragma once

#include "tree.cuh"
#include "v3.cuh"

// The fastest tree that runs on a single thread.
template <int STEPS>
__device__ __forceinline__ float price_tree_best(const Option& o) {
  return price_tree_v3<STEPS>(o);
}

// The notebook's one-thread tree. Updating in place is safe here: a single
// thread moves up through j, so values[j + 1] is always still the old one.
template <int STEPS>
__device__ float price_tree_v0(const Option& o) {
  const Tree tree = make_tree(o, STEPS);
  if (!tree.valid) return no_vol_price(o);

  float values[STEPS + 1];
  for (int j = 0; j <= STEPS; ++j) {
    values[j] = payoff(o, o.S0 * powf(tree.u, (float)(STEPS - j)) * powf(tree.d, (float)j));
  }
  for (int level = STEPS - 1; level >= 0; --level) {
    for (int j = 0; j <= level; ++j) {
      const float hold =
          (tree.p * values[j] + (1.0f - tree.p) * values[j + 1]) * tree.discount;
      const float spot = o.S0 * powf(tree.u, (float)(level - j)) * powf(tree.d, (float)j);
      values[j] = fmaxf(hold, payoff(o, spot));
    }
  }
  return values[0];
}

// The notebook's solver: 40 rounds of bisection, one thread per option. It
// always reports Solved, even for prices that no vol can produce.
template <int STEPS>
__global__ void iv_bisect_v0_kernel(const IvQuery* __restrict__ queries,
                                    IvResult* __restrict__ results, int n) {
  constexpr int kRounds = 40;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  const IvQuery q = queries[i];
  float low = 0.0001f, high = 4.0f;
  for (int round = 0; round < kRounds; ++round) {
    const float mid = 0.5f * (low + high);
    const float price = price_tree_v0<STEPS>({q.S0, q.K, q.T, q.r, mid, q.is_call});
    if (price < q.market_price) {
      low = mid;
    } else {
      high = mid;
    }
  }
  results[i] = {0.5f * (low + high), IvStatus::Solved, kRounds};
}
