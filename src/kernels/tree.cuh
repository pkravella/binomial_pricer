#pragma once

#include "../option.h"

// Per-step numbers shared by every tree kernel.
struct Tree {
  bool valid;  // false when the vol is too low for the up probability to be in [0, 1]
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

// Same rule as price_no_vol in cpu_pricer.cpp.
__device__ __forceinline__ float no_vol_price(const Option& o) {
  const float at_expiry = o.K * expf(-o.r * o.T);
  return fmaxf(payoff(o, o.S0), o.is_call ? o.S0 - at_expiry : at_expiry - o.S0);
}
