#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "check.h"
#include "cpu_pricer.h"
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

static void check_iv_version(IvVersion v, const char* name, int n) {
  const auto queries = make_iv_workload(n, 100);
  std::vector<IvResult> results(n, IvResult{kNan, IvStatus::NotConverged, 0});
  solve_iv_batch(v, queries.data(), results.data(), n, 100);

  std::vector<Option> solved(n);
  std::vector<double> repriced(n);
  for (int i = 0; i < n; ++i) {
    const IvQuery& q = queries[i];
    solved[i] = {q.S0, q.K, q.T, q.r, results[i].sigma, q.is_call};
  }
  price_reference_batch(solved.data(), repriced.data(), n, 100, kThreads);
  double worst = 0;
  int unsolved = 0;
  for (int i = 0; i < n; ++i) {
    unsolved += results[i].status != IvStatus::Solved || !std::isfinite(results[i].sigma);
    worst = std::max(worst, std::fabs(repriced[i] - queries[i].market_price));
  }
  std::printf("%s: %d unsolved, max repricing error $%.6f\n", name, unsolved, worst);
  CHECK(unsolved == 0);
  CHECK(worst < 0.01);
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

int main() {
  try {
    // V0 keeps the original powf(u, k), which magnifies the rounding error in u
    // as k grows, so it misses the 1 cent target at high step counts.
    check_version(PriceVersion::V0, "V0", 0.06);
    check_version(PriceVersion::V1, "V1");
    check_version(PriceVersion::V2, "V2");
    check_version(PriceVersion::V3, "V3");
    check_iv_version(IvVersion::BisectV0, "BisectV0", 10000);
    test_bad_arguments_are_rejected();
    test_timing_is_sane();
  } catch (const std::exception& e) {
    std::printf("unexpected exception: %s\n", e.what());
    return 1;
  }
  if (failures) std::printf("%d check(s) failed\n", failures);
  return failures != 0;
}
