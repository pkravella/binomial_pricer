#pragma once

#include "../option.h"

// The notebook's pricing kernel with its logic unchanged, kept for comparison.
//
// It has a race: each level is updated in place, so a thread can read
// vals[j + 1] after its neighbour has already overwritten it.
constexpr int kOriginalSteps = 100;

__global__ void price_original_kernel(const Option* __restrict__ opts,
                                      float* __restrict__ results, int n_options) {
  int opt_idx = blockIdx.x;
  if (opt_idx >= n_options) return;

  __shared__ float vals[kOriginalSteps + 1];

  Option o = opts[opt_idx];
  int tid = threadIdx.x;

  if (o.T <= 0.0f) {
    if (tid == 0)
      results[opt_idx] = o.is_call ? fmaxf(o.S0 - o.K, 0.0f) : fmaxf(o.K - o.S0, 0.0f);
    return;
  }

  float dt = o.T / kOriginalSteps;
  float u = expf(o.sigma * sqrtf(dt));
  float d = 1.0f / u;
  float df = expf(-o.r * dt);
  float p = (expf(o.r * dt) - d) / (u - d);

  for (int j = tid; j <= kOriginalSteps; j += blockDim.x) {
    float st = o.S0 * powf(u, (float)(kOriginalSteps - j)) * powf(d, (float)j);
    vals[j] = o.is_call ? fmaxf(st - o.K, 0.0f) : fmaxf(o.K - st, 0.0f);
  }
  __syncthreads();

  for (int level = kOriginalSteps - 1; level >= 0; --level) {
    for (int j = tid; j <= level; j += blockDim.x) {
      float cont = (p * vals[j] + (1.0f - p) * vals[j + 1]) * df;
      float st = o.S0 * powf(u, (float)(level - j)) * powf(d, (float)j);
      float exer = o.is_call ? fmaxf(st - o.K, 0.0f) : fmaxf(o.K - st, 0.0f);
      vals[j] = fmaxf(cont, exer);
    }
    __syncthreads();
  }

  if (tid == 0) results[opt_idx] = vals[0];
}
