#include "workload.h"

#include "cpu_pricer.h"

namespace {

// The strike, expiry, vol and call/put cycles line up again after 1,800 options.
constexpr int kPeriod = 1800;
constexpr double kMinTimeValue = 0.05;

Option benchmark_option(int i) {
  return {575.0f,
          500.0f + i % 200,
          static_cast<float>(i % 90 + 1) / 365.0f,
          0.045f,
          0.10f + (i % 30) * 0.01f,
          i % 2 == 0};
}

}  // namespace

std::vector<Option> make_price_workload(int n) {
  std::vector<Option> options(n);
  for (int i = 0; i < n; ++i) options[i] = benchmark_option(i);
  return options;
}

std::vector<IvQuery> make_iv_workload(int n, int steps) {
  std::vector<IvQuery> solvable;
  for (int i = 0; i < kPeriod; ++i) {
    const Option o = benchmark_option(i);
    const double price = price_reference(o, steps);
    if (price - price_no_vol(o) >= kMinTimeValue) {
      solvable.push_back({o.S0, o.K, o.T, o.r, static_cast<float>(price), o.is_call});
    }
  }
  std::vector<IvQuery> queries(n);
  for (int i = 0; i < n; ++i) queries[i] = solvable[i % solvable.size()];
  return queries;
}
