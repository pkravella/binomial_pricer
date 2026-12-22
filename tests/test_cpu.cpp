#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include "cpu_pricer.h"
#include "workload.h"

static int failures = 0;

#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition)) {                                               \
      std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
      ++failures;                                                     \
    }                                                                 \
  } while (0)

#define CHECK_NEAR(actual, expected, tolerance)                              \
  do {                                                                       \
    const double a = (actual), e = (expected);                               \
    if (!(std::fabs(a - e) <= (tolerance))) {                                \
      std::printf("%s:%d: %s = %.8f, expected %.8f\n", __FILE__, __LINE__,   \
                  #actual, a, e);                                            \
      ++failures;                                                            \
    }                                                                        \
  } while (0)

static const Option kAtmCall{575, 575, 30 / 365.0f, 0.045f, 0.18f, 1};
static const Option kAtmPut{575, 575, 30 / 365.0f, 0.045f, 0.18f, 0};

static const std::vector<Option> kEdgeCases{
    {600, 575, 0, 0.045f, 0.2f, 1},         // expires today
    {500, 575, 0, 0.045f, 0.2f, 0},
    {500, 575, 1, 0.045f, 0, 0},            // zero vol
    {575, 575, 1, 0.045f, 1e-4f, 1},        // vol too low for a valid tree
    {575, 575, 1, 0.045f, 1e-4f, 0},
    {575, 575, 1, 0, 0.2f, 1},              // zero rate
    {575, 575, 1, 0, 0.2f, 0},
    {575, 575, 1, -0.01f, 0.2f, 1},         // negative rate
    {575, 575, 1, -0.01f, 0.2f, 0},
};

static double black_scholes_call(const Option& o) {
  const double S = o.S0, K = o.K, T = o.T, r = o.r, v = o.sigma;
  const double d1 = (std::log(S / K) + (r + v * v / 2) * T) / (v * std::sqrt(T));
  const double d2 = d1 - v * std::sqrt(T);
  const auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
  return S * cdf(d1) - K * std::exp(-r * T) * cdf(d2);
}

static void test_reference_values() {
  CHECK_NEAR(price_reference(kAtmCall, 100), 12.8766, 1e-3);  // pricing_cpu.py
  CHECK_NEAR(price_reference(kAtmPut, 1000), 10.9370, 1e-3);  // pricing_cpu.py
  CHECK_NEAR(price_reference(kAtmCall, 1000), 12.9062, 5e-3);  // Black-Scholes
}

static void test_reference_converges_to_black_scholes() {
  // With no dividends an American call is never exercised early.
  const double exact = black_scholes_call(kAtmCall);
  const double coarse = std::fabs(price_reference(kAtmCall, 100) - exact);
  const double fine = std::fabs(price_reference(kAtmCall, 1000) - exact);
  CHECK(fine < coarse / 5);
}

static void test_reference_edge_cases() {
  CHECK_NEAR(price_reference({600, 575, 0, 0.045f, 0.2f, 1}, 100), 25.0, 1e-9);
  CHECK_NEAR(price_reference({500, 575, 1, 0.045f, 0, 0}, 100), 75.0, 1e-9);
  CHECK_NEAR(price_reference({575, 575, 1, 0.045f, 1e-4f, 1}, 100),
             575 - 575 * std::exp(-0.045), 1e-3);
  CHECK(std::isfinite(price_reference({575, 575, 1, -0.01f, 0.2f, 1}, 100)));
  // At zero rates American and European prices match, so put-call parity holds.
  CHECK_NEAR(price_reference({575, 575, 1, 0, 0.2f, 1}, 100),
             price_reference({575, 575, 1, 0, 0.2f, 0}, 100), 1e-9);
}

static void test_puts_are_worth_at_least_intrinsic() {
  for (const Option& o : make_price_workload(1000)) {
    if (!o.is_call) CHECK(price_reference(o, 100) >= std::max(o.K - o.S0, 0.0f) - 1e-9);
  }
}

static double max_fast_error(const std::vector<Option>& options, int steps, int threads) {
  const int n = static_cast<int>(options.size());
  std::vector<float> fast(n, std::numeric_limits<float>::quiet_NaN());
  std::vector<double> reference(n);
  price_cpu_fast(options.data(), fast.data(), n, steps, threads);
  price_reference_batch(options.data(), reference.data(), n, steps, threads);
  double worst = 0;
  for (int i = 0; i < n; ++i) {
    const double error = std::fabs(fast[i] - reference[i]);
    if (!(error <= worst)) worst = error;  // keeps NaN visible
    if (std::isnan(worst)) break;
  }
  return worst;
}

static void test_fast_matches_reference() {
  const int all = std::max(1u, std::thread::hardware_concurrency());
  const auto options = make_price_workload(100000);
  for (int threads : {1, all}) {
    const double error = max_fast_error(options, 100, threads);
    std::printf("fast CPU vs reference, %d thread(s): max error $%.6f\n", threads, error);
    CHECK(error < 0.01);
  }
  CHECK(max_fast_error(kEdgeCases, 100, 1) < 0.01);
  CHECK(max_fast_error(make_price_workload(1800), 101, all) < 0.01);  // odd step count
}

static void test_batches_fill_every_result() {
  price_cpu_fast(nullptr, nullptr, 0, 100, 4);
  price_reference_batch(nullptr, nullptr, 0, 100, 4);
  for (int n : {1, 3, 7}) {  // fewer options than threads, and uneven splits
    const auto options = make_price_workload(n);
    std::vector<double> batch(n, -1);
    price_reference_batch(options.data(), batch.data(), n, 100, 4);
    for (int i = 0; i < n; ++i) CHECK(batch[i] == price_reference(options[i], 100));
    CHECK(max_fast_error(options, 100, 4) < 0.01);
  }
}

static void test_price_workload_matches_notebook() {
  const auto options = make_price_workload(100000);
  CHECK(options.size() == 100000);
  const Option& o = options[12345];
  CHECK(o.S0 == 575 && o.K == 645 && o.r == 0.045f && o.is_call == 0);
  CHECK_NEAR(o.T, 16 / 365.0, 1e-7);
  CHECK_NEAR(o.sigma, 0.25, 1e-6);
}

static void test_iv_workload_is_solvable() {
  const auto queries = make_iv_workload(5000, 100);
  CHECK(queries.size() == 5000);
  int calls = 0;
  for (const IvQuery& q : queries) {
    const Option no_vol{q.S0, q.K, q.T, q.r, 0, q.is_call};
    const Option high_vol{q.S0, q.K, q.T, q.r, 0.40f, q.is_call};
    CHECK(q.market_price >= price_no_vol(no_vol) + 0.05 - 1e-4);
    CHECK(q.market_price < price_reference(high_vol, 100));
    calls += q.is_call;
  }
  CHECK(calls > 0 && calls < 5000);
}

int main() {
  test_reference_values();
  test_reference_converges_to_black_scholes();
  test_reference_edge_cases();
  test_puts_are_worth_at_least_intrinsic();
  test_fast_matches_reference();
  test_batches_fill_every_result();
  test_price_workload_matches_notebook();
  test_iv_workload_is_solvable();
  if (failures) std::printf("%d check(s) failed\n", failures);
  return failures != 0;
}
