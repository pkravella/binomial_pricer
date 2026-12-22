#pragma once

#include "../option.h"

// Per-step numbers shared by every tree kernel.
struct Tree {
  bool valid;  // false when the vol is too low for the up probability to be in [0, 1]
  float move;  // log of the up factor
  float u, d;
  float p;
  float discount;
};

__device__ __forceinline__ Tree make_tree(const Option& o, int steps) {
  const float dt = o.T / steps;
  Tree tree{};
  tree.valid = o.T > 0.0f && o.sigma > fabsf(o.r) * sqrtf(dt);
  if (!tree.valid) return tree;
  const float move = o.sigma * sqrtf(dt);
  tree.move = move;
  // expm1f avoids subtracting numbers that are both close to 1.
  const float down = expm1f(-move);
  tree.u = expf(move);
  tree.d = expf(-move);
  tree.p = (expm1f(o.r * dt) - down) / (expm1f(move) - down);
  tree.discount = expf(-o.r * dt);
  return tree;
}

__device__ __forceinline__ float payoff(const Option& o, float spot) {
  return fmaxf(o.is_call ? spot - o.K : o.K - spot, 0.0f);
}

// The tree only ever visits 2 * steps + 1 stock prices. Entry k of the price table
// is the price after k - steps net up moves, so node (level, j) is this entry:
__host__ __device__ __forceinline__ constexpr int table_index(int steps, int level, int j) {
  return steps + level - 2 * j;
}

__device__ __forceinline__ float table_price(const Option& o, const Tree& tree, int steps,
                                             int k) {
  return o.S0 * expf((k - steps) * tree.move);
}

// Same rule as price_no_vol in cpu_pricer.cpp.
__device__ __forceinline__ float no_vol_price(const Option& o) {
  const float at_expiry = o.K * expf(-o.r * fmaxf(o.T, 0.0f));  // T < 0: expired
  return fmaxf(payoff(o, o.S0), o.is_call ? o.S0 - at_expiry : at_expiry - o.S0);
}
