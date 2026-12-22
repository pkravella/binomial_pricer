#pragma once

#include "tree.cuh"

// V0: the original design (one block per option, powf at every node) with the
// race fixed. Each level reads one buffer and writes the other.
template <int STEPS>
__global__ void price_v0_kernel(const Option* __restrict__ options,
                                float* __restrict__ results) {
  __shared__ float values[2][STEPS + 1];

  const Option o = options[blockIdx.x];
  const int thread = threadIdx.x;
  const Tree tree = make_tree(o, STEPS);
  if (!tree.valid) {
    if (thread == 0) results[blockIdx.x] = no_vol_price(o);
    return;
  }

  int current = 0;
  for (int j = thread; j <= STEPS; j += blockDim.x) {
    const float spot = o.S0 * powf(tree.u, (float)(STEPS - j)) * powf(tree.d, (float)j);
    values[current][j] = payoff(o, spot);
  }
  __syncthreads();

  for (int level = STEPS - 1; level >= 0; --level) {
    const int next = 1 - current;
    for (int j = thread; j <= level; j += blockDim.x) {
      const float hold =
          (tree.p * values[current][j] + (1.0f - tree.p) * values[current][j + 1]) *
          tree.discount;
      const float spot = o.S0 * powf(tree.u, (float)(level - j)) * powf(tree.d, (float)j);
      values[next][j] = fmaxf(hold, payoff(o, spot));
    }
    __syncthreads();
    current = next;
  }

  if (thread == 0) results[blockIdx.x] = values[current][0];
}
