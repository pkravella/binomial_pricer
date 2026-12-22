#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "check.h"
#include "cpu_pricer.h"
#include "gpu_context.h"
#include "gpu_pricer.h"
#include "workload.h"

static const int kThreads = std::max(1u, std::thread::hardware_concurrency());
static const float kNan = std::numeric_limits<float>::quiet_NaN();

// NaN if any result is missing.
static double max_abs_error(PriceVersion v, const std::vector<Option>& options, int steps) {
  const int n = static_cast<int>(options.size());
  std::vector<float> gpu(n, kNan);
  std::vector<double> reference(n);
  price_batch(v, options.data(), gpu.data(), n, steps);
  price_reference_batch(options.data(), reference.data(), n, steps, kThreads);
  double worst = 0;
  for (int i = 0; i < n; ++i) {
    const double error = std::fabs(gpu[i] - reference[i]);
    if (std::isnan(error)) return error;
    worst = std::max(worst, error);
  }
  return worst;
}

// The race in the original kernel made prices change from run to run.
static bool is_repeatable(PriceVersion v) {
  const auto options = make_price_workload(100000);
  const int n = static_cast<int>(options.size());
  std::vector<float> first(n), again(n);
  price_batch(v, options.data(), first.data(), n, 100);
  for (int run = 0; run < 5; ++run) {
    price_batch(v, options.data(), again.data(), n, 100);
    if (again != first) return false;
  }
  return true;
}

// max_deep_error is the limit at 500 and 1,000 steps.
static void check_version(PriceVersion v, const char* name, double max_deep_error = 0.01) {
  const double error = max_abs_error(v, make_price_workload(100000), 100);
  std::printf("%s vs reference, 100 steps: max error $%.6f\n", name, error);
  CHECK(error < 0.01);
  for (int steps : {500, 1000}) {
    const double deep_error = max_abs_error(v, make_price_workload(1800), steps);
    std::printf("%s vs reference, %d steps: max error $%.6f\n", name, steps, deep_error);
    CHECK(deep_error < max_deep_error);
  }
  for (int n : {0, 1, 127, 129, 1000}) CHECK(max_abs_error(v, make_price_workload(n), 100) < 0.01);
  CHECK(max_abs_error(v, kEdgeCases, 100) < 0.01);
  CHECK(is_repeatable(v));
}

// Every query must be solved, and the solved vol must reproduce the market price.
static void check_solved(IvVersion v, const char* name, const std::vector<IvQuery>& queries,
                         int steps, double max_mean_evals, double max_error = 0.01) {
  const int n = static_cast<int>(queries.size());
  std::vector<IvResult> results(n, IvResult{kNan, IvStatus::NotConverged, 0});
  solve_iv_batch(v, queries.data(), results.data(), n, steps);

  std::vector<Option> solved(n);
  std::vector<double> repriced(n);
  for (int i = 0; i < n; ++i) {
    const IvQuery& q = queries[i];
    solved[i] = {q.S0, q.K, q.T, q.r, results[i].sigma, q.is_call};
  }
  price_reference_batch(solved.data(), repriced.data(), n, steps, kThreads);
  double worst = 0, total_evals = 0;
  int unsolved = 0, max_evals = 0;
  for (int i = 0; i < n; ++i) {
    unsolved += results[i].status != IvStatus::Solved || !std::isfinite(results[i].sigma);
    worst = std::max(worst, std::fabs(repriced[i] - queries[i].market_price));
    total_evals += results[i].tree_evals;
    max_evals = std::max(max_evals, results[i].tree_evals);
  }
  const double mean_evals = n ? total_evals / n : 0;
  std::printf("%s, %d steps, %d queries: %d unsolved, max repricing error $%.6f, "
              "tree evals: mean %.2f, max %d\n",
              name, steps, n, unsolved, worst, mean_evals, max_evals);
  CHECK(unsolved == 0);
  CHECK(worst < max_error);
  CHECK(mean_evals <= max_mean_evals);
  CHECK(max_evals <= 40);
}

// A wide spread of vols, expiries, strikes and rates. Strikes scale with the stock price.
static std::vector<Option> make_wide_options(float S0) {
  std::vector<Option> options;
  for (float sigma : {0.03f, 0.1f, 0.5f, 1.5f, 3.0f}) {
    for (float T : {1 / 365.0f, 30 / 365.0f, 1.0f, 2.0f}) {
      for (float K : {300.0f, 500.0f, 575.0f, 650.0f, 1000.0f}) {
        for (float r : {-0.01f, 0.0f, 0.045f}) {
          for (int is_call : {0, 1}) options.push_back({S0, K * S0 / 575, T, r, sigma, is_call});
        }
      }
    }
  }
  return options;
}

// Leaves out options whose price barely depends on vol.
static std::vector<IvQuery> make_wide_iv_queries(float S0, int steps) {
  std::vector<IvQuery> queries;
  for (const Option& o : make_wide_options(S0)) {
    const double price = price_reference(o, steps);
    if (price - price_no_vol(o) < 0.05 * S0 / 575) continue;
    queries.push_back({o.S0, o.K, o.T, o.r, static_cast<float>(price), o.is_call});
  }
  return queries;
}

static void test_v4_solves_every_solvable_query() {
  check_solved(IvVersion::V4, "V4", make_iv_workload(100000, 100), 100, 10);
  for (int steps : {500, 1000}) {
    check_solved(IvVersion::V4, "V4", make_iv_workload(1800, steps), steps, 10);
  }
  for (int n : {0, 1, 257}) check_solved(IvVersion::V4, "V4", make_iv_workload(n, 100), 100, 10);
}

// Single-precision rounding in the tree grows with the stock price and the number of
// steps, by up to about one part in 2^23 per step on these options. The solver can't
// do better than its tree, so its limit grows too.
static double rounding_limit(float S0, int steps) {
  return std::max(0.01, 1.25 * S0 * steps / (1 << 23));
}

static void test_wide_mix() {
  for (int steps : {100, 500, 1000}) {
    const double error = max_abs_error(PriceVersion::V3, make_wide_options(575), steps);
    std::printf("V3_wide vs reference, %d steps: max error $%.6f\n", steps, error);
    CHECK(error < rounding_limit(575, steps));
    check_solved(IvVersion::V4, "V4 wide", make_wide_iv_queries(575, steps), steps, 40,
                 rounding_limit(575, steps));
    check_solved(IvVersion::V4, "V4 wide S0=6000", make_wide_iv_queries(6000, steps), steps, 40,
                 rounding_limit(6000, steps));
  }
}

// Stock prices at the top of a tree this wide are too big for a float.
static void test_v3_handles_very_high_vol() {
  for (float S0 : {575.0f, 6000.0f}) {
    const std::vector<Option> options{{S0, S0, 2, 0.045f, 2, 1}, {S0, S0, 2, 0.045f, 2, 0},
                                      {S0, S0, 2, 0.045f, 4, 1}, {S0, S0, 2, 0.045f, 4, 0}};
    const double error = max_abs_error(PriceVersion::V3, options, 1000);
    std::printf("V3 at very high vol, S0=%g: max error $%.6f\n", S0, error);
    CHECK(error < rounding_limit(S0, 1000));
  }
}

static void test_v3_returns_nan_for_nan_inputs() {
  const Option good{575, 575, 1, 0.045f, 0.2f, 1};
  std::vector<Option> options(5, good);
  options[0].S0 = options[1].K = options[2].T = options[3].r = options[4].sigma = kNan;
  std::vector<float> prices(5, 0);
  price_batch(PriceVersion::V3, options.data(), prices.data(), 5, 100);
  for (float price : prices) CHECK(std::isnan(price));
}

static void test_v4_reports_unsolvable_prices() {
  const float T = 30 / 365.0f, inf = std::numeric_limits<float>::infinity();
  const struct {
    IvQuery query;
    IvStatus expected;
  } cases[] = {
      {{600, 575, T, 0.045f, 10, 1}, IvStatus::BelowRange},  // below intrinsic
      {{500, 575, T, 0.045f, 75, 0}, IvStatus::BelowRange},  // put at intrinsic: vol not unique
      {{575, 575, T, 0.045f, 0, 1}, IvStatus::BelowRange},
      {{575, 575, T, 0.045f, 590, 1}, IvStatus::AboveRange},  // above spot
      {{575, 575, 2, 0.045f, 590, 1}, IvStatus::AboveRange},
      {{575, 575, T, 0.045f, 580, 0}, IvStatus::AboveRange},  // put above strike
      {{575, 575, T, 0.045f, kNan, 1}, IvStatus::InvalidInput},
      {{575, 575, T, 0.045f, inf, 1}, IvStatus::InvalidInput},
      {{575, 575, T, kNan, 5, 1}, IvStatus::InvalidInput},
      {{575, 575, 0, 0.045f, 5, 1}, IvStatus::InvalidInput},  // expired
      {{0, 575, T, 0.045f, 5, 1}, IvStatus::InvalidInput},
      {{575, -1, T, 0.045f, 5, 1}, IvStatus::InvalidInput},
  };
  for (int steps : {100, 1000}) {
    for (const auto& c : cases) {
      IvResult result{0, IvStatus::NotConverged, -1};
      solve_iv_batch(IvVersion::V4, &c.query, &result, 1, steps);
      if (result.status != c.expected) {
        std::printf("S0=%g K=%g T=%g r=%g price=%g, %d steps: status %d, expected %d\n",
                    c.query.S0, c.query.K, c.query.T, c.query.r, c.query.market_price, steps,
                    static_cast<int>(result.status), static_cast<int>(c.expected));
      }
      CHECK(result.status == c.expected);
      CHECK(std::isnan(result.sigma));
      CHECK(result.tree_evals >= 0 && result.tree_evals <= 40);
    }
  }
}

template <typename Call>
static bool rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

static void test_bad_arguments_are_rejected() {
  const auto options = make_price_workload(1);
  float out;
  CHECK(rejects([&] { price_batch(PriceVersion::V0, options.data(), &out, 1, 99); }));
  CHECK(rejects([&] { price_batch(PriceVersion::V0, options.data(), &out, -1, 100); }));
  CHECK(rejects([&] { price_batch(PriceVersion::Original, options.data(), &out, 1, 500); }));
}

static void test_timing_is_sane() {
  const auto options = make_price_workload(100000);
  std::vector<float> out(options.size());
  const Timing t = price_batch(PriceVersion::V0, options.data(), out.data(), 100000, 100);
  CHECK(t.compute_ms > 0);
  CHECK(t.end_to_end_ms > t.compute_ms);
}

static bool same(float a, float b) { return a == b; }
static bool same(const IvResult& a, const IvResult& b) {
  const bool same_vol = a.sigma == b.sigma || (std::isnan(a.sigma) && std::isnan(b.sigma));
  return same_vol && a.status == b.status && a.tree_evals == b.tree_evals;
}

// Compares with the calls that don't use a context. The extra element at the end
// catches writes past n.
static bool context_prices_match(GpuContext& context, PriceVersion v,
                                 const std::vector<Option>& in, int steps) {
  const int n = static_cast<int>(in.size());
  std::vector<float> expected(n + 1, -1), actual(n + 1, -1);
  price_batch(v, in.data(), expected.data(), n, steps);
  context.price(v, in.data(), actual.data(), n, steps);
  return std::equal(actual.begin(), actual.end(), expected.begin(),
                    [](float a, float b) { return same(a, b); });
}

static bool context_vols_match(GpuContext& context, IvVersion v, const std::vector<IvQuery>& in,
                               int steps) {
  const int n = static_cast<int>(in.size());
  const IvResult unset{-1, IvStatus::NotConverged, -1};
  std::vector<IvResult> expected(n + 1, unset), actual(n + 1, unset);
  solve_iv_batch(v, in.data(), expected.data(), n, steps);
  context.solve_iv(v, in.data(), actual.data(), n, steps);
  return std::equal(actual.begin(), actual.end(), expected.begin(),
                    [](const IvResult& a, const IvResult& b) { return same(a, b); });
}

static void test_context_matches_plain_calls() {
  GpuContext context(1000, 2);
  for (int n : {0, 1, 999, 1000, 1001, 100000}) {
    CHECK(context_prices_match(context, PriceVersion::V3, make_price_workload(n), 100));
    CHECK(context_vols_match(context, IvVersion::V4, make_iv_workload(n, 100), 100));
  }
  // Every version has its own launch, so check that each one gets the right arguments.
  const auto options = make_price_workload(2500);
  for (PriceVersion v : {PriceVersion::V0, PriceVersion::V1, PriceVersion::V2}) {
    CHECK(context_prices_match(context, v, options, 100));
  }
  for (IvVersion v : {IvVersion::BisectV0, IvVersion::BisectBest}) {
    CHECK(context_vols_match(context, v, make_iv_workload(2500, 100), 100));
  }
  for (int steps : {500, 1000}) {
    CHECK(context_prices_match(context, PriceVersion::V3, options, steps));
    CHECK(context_vols_match(context, IvVersion::V4, make_iv_workload(2500, steps), steps));
  }
}

static void test_context_can_be_reused() {
  GpuContext context(1000, 3);
  auto options = make_price_workload(5500);
  CHECK(context_prices_match(context, PriceVersion::V3, options, 100));
  std::reverse(options.begin(), options.end());
  for (Option& o : options) o.sigma *= 1.5f;
  CHECK(context_prices_match(context, PriceVersion::V3, options, 100));
  options.resize(1500);  // fewer chunks than last time
  CHECK(context_prices_match(context, PriceVersion::V3, options, 100));
}

static void test_context_rejects_bad_arguments() {
  CHECK(rejects([] { GpuContext(0, 1); }));
  CHECK(rejects([] { GpuContext(1000, 0); }));
  GpuContext context(1000, 2);
  const auto options = make_price_workload(1);
  float out;
  CHECK(rejects([&] { context.price(PriceVersion::V3, options.data(), &out, 1, 99); }));
  CHECK(rejects([&] { context.price(PriceVersion::V3, options.data(), &out, -1, 100); }));
}

static void test_context_timing_is_sane() {
  const auto options = make_price_workload(100000);
  std::vector<float> out(options.size());
  GpuContext context(25000, 1);  // one stream, so kernel times can't overlap
  const Timing t = context.price(PriceVersion::V3, options.data(), out.data(), 100000, 100);
  CHECK(t.compute_ms > 0);
  CHECK(t.end_to_end_ms > t.compute_ms);
}

int main() {
  try {
    // V0 keeps the original powf(u, k), which magnifies the rounding error in u
    // as k grows, so it misses the 1 cent target at high step counts.
    check_version(PriceVersion::V0, "V0", 0.06);
    check_version(PriceVersion::V1, "V1");
    check_version(PriceVersion::V2, "V2");
    check_version(PriceVersion::V3, "V3");
    check_solved(IvVersion::BisectV0, "BisectV0", make_iv_workload(10000, 100), 100, 40);
    check_solved(IvVersion::BisectBest, "BisectBest", make_iv_workload(10000, 100), 100, 40);
    test_v4_solves_every_solvable_query();
    test_wide_mix();
    test_v3_handles_very_high_vol();
    test_v3_returns_nan_for_nan_inputs();
    test_v4_reports_unsolvable_prices();
    test_bad_arguments_are_rejected();
    test_timing_is_sane();
    test_context_matches_plain_calls();
    test_context_can_be_reused();
    test_context_rejects_bad_arguments();
    test_context_timing_is_sane();
  } catch (const std::exception& e) {
    std::printf("unexpected exception: %s\n", e.what());
    return 1;
  }
  if (failures) std::printf("%d check(s) failed\n", failures);
  return failures != 0;
}
