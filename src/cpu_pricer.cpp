#include "cpu_pricer.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace {

// Below this vol the up probability would leave [0, 1], so the tree isn't valid.
bool tree_is_valid(const Option& o, int steps) {
  return o.T > 0 && o.sigma > std::fabs(o.r) * std::sqrt(static_cast<double>(o.T) / steps);
}

double payoff(const Option& o, double spot) {
  return std::max(o.is_call ? spot - o.K : o.K - spot, 0.0);
}

// Runs work(begin, end) over [0, n), split evenly across threads.
template <typename Work>
void parallel_for(int n, int threads, Work work) {
  threads = std::clamp(threads, 1, std::max(n, 1));
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) {
    pool.emplace_back(work, static_cast<int>(static_cast<long long>(n) * t / threads),
                      static_cast<int>(static_cast<long long>(n) * (t + 1) / threads));
  }
  work(0, n / threads);
  for (std::thread& thread : pool) thread.join();
}

// Every level reuses the same 2 * steps + 1 stock prices. Even and odd distances
// from expiry use separate halves of them, so storing the exercise values that way
// keeps each level contiguous and lets the inner loop vectorize.
struct Scratch {
  explicit Scratch(int steps) : values(steps + 1), even(steps + 1), odd(steps + 1) {}
  std::vector<float> values, even, odd;
};

float price_fast(const Option& o, int steps, Scratch& scratch) {
  if (!tree_is_valid(o, steps)) return static_cast<float>(price_no_vol(o));

  const float dt = o.T / steps;
  const float move = o.sigma * std::sqrt(dt);
  // expm1 avoids subtracting numbers that are both close to 1.
  const float down = std::expm1(-move);
  const float p = (std::expm1(o.r * dt) - down) / (std::expm1(move) - down);
  const float discount = std::exp(-o.r * dt);
  const float up_weight = p * discount;
  const float down_weight = (1 - p) * discount;

  const float sign = o.is_call ? 1.0f : -1.0f;
  const auto exercise = [&](int ups) {
    return std::max(sign * (o.S0 * std::exp(ups * move) - o.K), 0.0f);
  };
  for (int j = 0; j <= steps; ++j) scratch.even[j] = exercise(steps - 2 * j);
  for (int j = 0; j < steps; ++j) scratch.odd[j] = exercise(steps - 1 - 2 * j);

  float* values = scratch.values.data();
  std::copy(scratch.even.begin(), scratch.even.end(), values);
  for (int level = steps - 1; level >= 0; --level) {
    const int from_expiry = steps - level;
    const float* now =
        (from_expiry % 2 ? scratch.odd.data() : scratch.even.data()) + from_expiry / 2;
    for (int j = 0; j <= level; ++j) {
      const float hold = up_weight * values[j] + down_weight * values[j + 1];
      values[j] = hold > now[j] ? hold : now[j];
    }
  }
  return values[0];
}

}  // namespace

double price_no_vol(const Option& o) {
  const double S = o.S0, K = o.K;
  // The payoff only rises or only falls over time, so the best moment to
  // exercise is either now or at expiry.
  const double at_expiry = K * std::exp(-static_cast<double>(o.r) * std::max(o.T, 0.0f));  // T < 0: expired
  return std::max(payoff(o, S), o.is_call ? S - at_expiry : at_expiry - S);
}

double price_reference(const Option& o, int steps) {
  if (!tree_is_valid(o, steps)) return price_no_vol(o);

  const double dt = static_cast<double>(o.T) / steps;
  const double move = o.sigma * std::sqrt(dt);
  const double u = std::exp(move), d = std::exp(-move);
  const double p = (std::exp(o.r * dt) - d) / (u - d);
  const double discount = std::exp(-o.r * dt);

  // spot[steps + k] is the stock price after k net up moves.
  std::vector<double> spot(2 * steps + 1);
  for (int k = -steps; k <= steps; ++k) spot[steps + k] = o.S0 * std::exp(k * move);

  std::vector<double> values(steps + 1);
  for (int j = 0; j <= steps; ++j) values[j] = payoff(o, spot[2 * steps - 2 * j]);
  for (int level = steps - 1; level >= 0; --level) {
    for (int j = 0; j <= level; ++j) {
      const double hold = (p * values[j] + (1 - p) * values[j + 1]) * discount;
      values[j] = std::max(hold, payoff(o, spot[steps + level - 2 * j]));
    }
  }
  return values[0];
}

void price_reference_batch(const Option* in, double* out, int n, int steps, int threads) {
  parallel_for(n, threads, [=](int begin, int end) {
    for (int i = begin; i < end; ++i) out[i] = price_reference(in[i], steps);
  });
}

void price_cpu_fast(const Option* in, float* out, int n, int steps, int threads) {
  parallel_for(n, threads, [=](int begin, int end) {
    Scratch scratch(steps);
    for (int i = begin; i < end; ++i) out[i] = price_fast(in[i], steps, scratch);
  });
}
