#pragma once

#include <cfloat>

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

constexpr float kMaxVol = 4.0f;

// The notebook's solver: 40 rounds of bisection, one thread per option. It
// always reports Solved, even for prices that no vol can produce. BEST_TREE swaps
// in the fastest tree and leaves the search alone.
template <int STEPS, bool BEST_TREE>
__global__ void iv_bisect_kernel(const IvQuery* __restrict__ queries,
                                 IvResult* __restrict__ results, int n) {
  constexpr int kRounds = 40;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  const IvQuery q = queries[i];
  float low = 0.0001f, high = kMaxVol;
  for (int round = 0; round < kRounds; ++round) {
    const float mid = 0.5f * (low + high);
    const Option o{q.S0, q.K, q.T, q.r, mid, q.is_call};
    float price;
    if constexpr (BEST_TREE) {
      price = price_tree_best<STEPS>(o);
    } else {
      price = price_tree_v0<STEPS>(o);
    }
    if (price < q.market_price) {
      low = mid;
    } else {
      high = mid;
    }
  }
  results[i] = {0.5f * (low + high), IvStatus::Solved, kRounds};
}

__device__ __forceinline__ bool is_valid(const IvQuery& q) {
  return q.S0 > 0.0f && q.K > 0.0f && q.T > 0.0f && isfinite(q.S0) && isfinite(q.K) &&
         isfinite(q.T) && isfinite(q.r) && isfinite(q.market_price);
}

// How fast a European price rises with vol. Close enough to the American tree's
// slope to aim Newton steps with.
__device__ __forceinline__ float black_scholes_vega(const IvQuery& q, float sigma) {
  const float root_T = sqrtf(q.T);
  const float d1 = (logf(q.S0 / q.K) + (q.r + 0.5f * sigma * sigma) * q.T) / (sigma * root_T);
  return q.S0 * root_T * 0.3989423f * expf(-0.5f * d1 * d1);
}

// Newton's method, kept inside a bracket that always holds the answer. When a step
// would leave the bracket, or the last one didn't halve the error, it bisects.
template <int STEPS>
__device__ IvResult solve_iv_v4(const IvQuery& q) {
  constexpr int kMaxEvals = 40;
  constexpr float kTolerance = 0.002f;     // dollars
  constexpr float kMinTimeValue = 0.005f;  // below this, many vols give the same price

  if (!is_valid(q)) return {NAN, IvStatus::InvalidInput, 0};
  // Any lower and the up probability would leave [0, 1].
  float low = fmaxf(1e-4f, 1.01f * fabsf(q.r) * sqrtf(q.T / STEPS));
  float high = kMaxVol;
  if (low >= high) return {NAN, IvStatus::InvalidInput, 0};

  int evals = 0;
  const auto price_at = [&](float sigma) {
    ++evals;
    return price_tree_best<STEPS>({q.S0, q.K, q.T, q.r, sigma, q.is_call});
  };
  if (q.market_price <= price_at(low) + kMinTimeValue) return {NAN, IvStatus::BelowRange, evals};
  // A call is never worth more than the stock, but rounding can push it just above.
  const float most = q.is_call ? fminf(price_at(high), q.S0) : price_at(high);
  if (q.market_price > most) return {NAN, IvStatus::AboveRange, evals};

  // Vega peaks near this vol, so Newton steps from here rarely overshoot. It's
  // zero at the money, where the price is close to linear and any start works.
  const float peak = sqrtf(2.0f * fabsf(logf(q.S0 / q.K) + q.r * q.T) / q.T);
  float sigma = fminf(fmaxf(peak, fmaxf(0.1f, 2.0f * low)), 0.5f * high);
  float last_sigma = 0.0f, last_error = INFINITY;
  float best_sigma = 0.0f, best_error = INFINITY;
  while (evals < kMaxEvals) {
    const float error = price_at(sigma) - q.market_price;
    if (fabsf(error) < kTolerance) return {sigma, IvStatus::Solved, evals};
    if (fabsf(error) < best_error) {
      best_sigma = sigma;
      best_error = fabsf(error);
    }
    if (error < 0.0f) {
      low = sigma;
    } else {
      high = sigma;
    }
    if (high - low <= 4.0f * FLT_EPSILON * high) break;  // nothing left to search
    // Near early exercise the real slope can be half of vega, which makes steps too
    // short. Use the slope between the last two trees when it's the smaller one. On
    // the first pass it's -infinity, so vega is used.
    float slope = black_scholes_vega(q, sigma);
    const float measured = (error - last_error) / (sigma - last_sigma);
    if (measured > 0.0f) slope = fminf(slope, measured);
    const float next = sigma - error / slope;
    const bool improving = fabsf(error) <= 0.5f * fabsf(last_error);
    last_sigma = sigma;
    last_error = error;
    // Written so that a NaN step also bisects.
    sigma = improving && next > low && next < high ? next : 0.5f * (low + high);
  }
  // Rounding in the tree grows with the stock price and step count, so on big trees
  // there may be no vol within the tolerance. Then the closest one is the answer, as
  // long as rounding explains the gap. A quarter of the worst case covers every test.
  const float rounding = 0.25f * FLT_EPSILON * STEPS * q.S0;
  if (best_error < rounding) return {best_sigma, IvStatus::Solved, evals};
  return {NAN, IvStatus::NotConverged, evals};
}

// V4: a solver that needs far fewer trees, and says so when there's no answer.
template <int STEPS>
__global__ void iv_v4_kernel(const IvQuery* __restrict__ queries,
                             IvResult* __restrict__ results, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) results[i] = solve_iv_v4<STEPS>(queries[i]);
}
