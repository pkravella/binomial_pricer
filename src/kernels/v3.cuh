#pragma once

#include "tree.cuh"

// Tree levels handled by each pass over the value array. Raising it cuts memory
// traffic but uses more registers and wastes more work at the start of each pass.
// 32 was the fastest of 8 to 50 on a T4 at every step count (results/v3/notes.md).
#ifndef V3_LEVELS
#define V3_LEVELS 32
#endif

// Moves the value array back LEVELS levels, starting from `level`, in one sweep.
//
// newest[m] is the latest value worked out m levels back. Reading column j gives
// one more value at every level: node (level - m, j - m) needs only newest[m - 1]
// from this column and from the one before. For j < m the node is off the edge of
// the tree. Those are computed anyway, but no real node ever uses them.
//
// The loops over m are fully unrolled so that newest and up stay in registers.
template <int LEVELS, bool FROM_EXPIRY>
__device__ __forceinline__ void step_back(const Option& o, const Tree& tree, float* values,
                                          int level) {
  // Prices are signed so that calls and puts both exercise for spot - strike.
  const float sign = o.is_call ? 1.0f : -1.0f;
  const float spot = sign * o.S0;
  const float strike = sign * o.K;
  const float up_weight = tree.p * tree.discount;
  const float down_weight = (1.0f - tree.p) * tree.discount;

  float up[LEVELS + 1];  // price factor for m net up moves
  float newest[LEVELS + 1];
#pragma unroll
  for (int m = 0; m <= LEVELS; ++m) {
    up[m] = expf(m * tree.move);
    newest[m] = 0.0f;
  }

  for (int j = 0; j <= level; ++j) {
    // Node (level - m, j - m) has level - 2j + m net up moves.
    // The cap stops the price overflowing at very high vol. Only nodes far too
    // unlikely to affect the result ever reach it.
    const float base = spot * expf(fminf((level - 2 * j) * tree.move, 70.0f));
    float value = FROM_EXPIRY ? fmaxf(base - strike, 0.0f) : values[j];
#pragma unroll
    for (int m = 1; m <= LEVELS; ++m) {
      const float hold = fmaf(up_weight, newest[m - 1], down_weight * value);
      newest[m - 1] = value;
      // hold is never negative, so there's no need to compare with 0 as well.
      value = fmaxf(hold, fmaf(base, up[m], -strike));
    }
    if (j >= LEVELS) values[j - LEVELS] = value;
  }
}

// V2's tree, with several levels per pass to keep most values out of memory.
template <int STEPS>
__device__ float price_tree_v3(const Option& o) {
  constexpr int kLevels = V3_LEVELS;
  constexpr int kLeftover = STEPS % kLevels;
  static_assert(kLevels <= STEPS);

  const Tree tree = make_tree(o, STEPS);
  if (!tree.valid) return no_vol_price(o);

  float values[STEPS - kLevels + 1];
  step_back<kLevels, true>(o, tree, values, STEPS);
  int level = STEPS - kLevels;
  for (; level >= kLevels; level -= kLevels) step_back<kLevels, false>(o, tree, values, level);
  if constexpr (kLeftover > 0) step_back<kLeftover, false>(o, tree, values, level);
  return values[0];
}

template <int STEPS>
__global__ void price_v3_kernel(const Option* __restrict__ options,
                                float* __restrict__ results, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Option o = options[i];
  // The tree's fmaxf calls drop NaNs, which would turn a bad input into a normal price.
  const bool has_nan = isnan(o.S0 + o.K + o.T + o.r + o.sigma);
  results[i] = has_nan ? NAN : price_tree_v3<STEPS>(o);
}
