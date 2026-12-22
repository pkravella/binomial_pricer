#pragma once

#include "tree.cuh"

// V1: V0 with powf at every node replaced by a table of stock prices.
template <int STEPS>
__global__ void price_v1_kernel(const Option* __restrict__ options,
                                float* __restrict__ results) {
  __shared__ float values[2][STEPS + 1];
  __shared__ float prices[2 * STEPS + 1];

  const Option o = options[blockIdx.x];
  const int thread = threadIdx.x;
  const Tree tree = make_tree(o, STEPS);
  if (!tree.valid) {
    if (thread == 0) results[blockIdx.x] = no_vol_price(o);
    return;
  }

  for (int k = thread; k <= 2 * STEPS; k += blockDim.x) {
    prices[k] = table_price(o, tree, STEPS, k);
  }
  __syncthreads();

  int current = 0;
  for (int j = thread; j <= STEPS; j += blockDim.x) {
    values[current][j] = payoff(o, prices[table_index(STEPS, STEPS, j)]);
  }
  __syncthreads();

  for (int level = STEPS - 1; level >= 0; --level) {
    const int next = 1 - current;
    for (int j = thread; j <= level; j += blockDim.x) {
      const float hold =
          (tree.p * values[current][j] + (1.0f - tree.p) * values[current][j + 1]) *
          tree.discount;
      values[next][j] = fmaxf(hold, payoff(o, prices[table_index(STEPS, level, j)]));
    }
    __syncthreads();
    current = next;
  }

  if (thread == 0) results[blockIdx.x] = values[current][0];
}
