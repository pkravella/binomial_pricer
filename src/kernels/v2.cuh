#pragma once

#include "tree.cuh"

// One thread prices a whole option using its own arrays. Updating values in
// place is safe because one thread moves up through j.
template <int STEPS>
__device__ float price_tree_v2(const Option& o) {
  const Tree tree = make_tree(o, STEPS);
  if (!tree.valid) return no_vol_price(o);

  float prices[2 * STEPS + 1];
  for (int k = 0; k <= 2 * STEPS; ++k) prices[k] = table_price(o, tree, STEPS, k);

  float values[STEPS + 1];
  for (int j = 0; j <= STEPS; ++j) {
    values[j] = payoff(o, prices[table_index(STEPS, STEPS, j)]);
  }
  for (int level = STEPS - 1; level >= 0; --level) {
    float upper = values[0];
    for (int j = 0; j <= level; ++j) {
      const float lower = values[j + 1];
      const float hold = (tree.p * upper + (1.0f - tree.p) * lower) * tree.discount;
      values[j] = fmaxf(hold, payoff(o, prices[table_index(STEPS, level, j)]));
      upper = lower;
    }
  }
  return values[0];
}

// V2: one option per thread, with no shared memory and no syncing.
template <int STEPS>
__global__ void price_v2_kernel(const Option* __restrict__ options,
                                float* __restrict__ results, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) results[i] = price_tree_v2<STEPS>(options[i]);
}
