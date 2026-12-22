// Times one version of the pricer or IV solver and writes the result as JSON.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cpu_pricer.h"
#include "cuda_util.h"
#include "gpu_context.h"
#include "gpu_pricer.h"
#include "workload.h"

namespace {

using Clock = std::chrono::steady_clock;

const std::map<std::string, PriceVersion> kPriceVersions{
    {"original", PriceVersion::Original}, {"v0", PriceVersion::V0}, {"v1", PriceVersion::V1},
    {"v2", PriceVersion::V2},             {"v3", PriceVersion::V3}};
const std::map<std::string, IvVersion> kIvVersions{{"bisectv0", IvVersion::BisectV0},
                                                   {"bisectbest", IvVersion::BisectBest},
                                                   {"v4", IvVersion::V4}};

struct Args {
  std::string mode = "price", version = "v0", json;
  int steps = 100, n = 100000, runs = 10;
  int threads = std::max(1u, std::thread::hardware_concurrency());
  bool context = false;
  int chunk = 0, streams = 0;  // 0: not given
};

struct Range {
  explicit Range(const char* name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
};

struct Summary {
  double median, min, max;
};

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int positive_int(const std::string& text) {
  size_t used = 0;
  int value = 0;
  try {
    value = std::stoi(text, &used);
  } catch (const std::exception&) {
  }
  if (used != text.size() || value < 1) {
    throw std::invalid_argument("expected a positive number, got '" + text + "'");
  }
  return value;
}

Args parse(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--context") {
      args.context = true;
      continue;
    }
    if (++i == argc) throw std::invalid_argument("missing value for " + flag);
    const std::string value = argv[i];
    if (flag == "--mode") args.mode = value;
    else if (flag == "--version") args.version = value;
    else if (flag == "--json") args.json = value;
    else if (flag == "--steps") args.steps = positive_int(value);
    else if (flag == "--n") args.n = positive_int(value);
    else if (flag == "--runs") args.runs = positive_int(value);
    else if (flag == "--threads") args.threads = positive_int(value);
    else if (flag == "--chunk") args.chunk = positive_int(value);
    else if (flag == "--streams") args.streams = positive_int(value);
    else throw std::invalid_argument("unknown flag " + flag);
  }
  if (args.context) {
    if (args.mode == "cpu") throw std::invalid_argument("cpu mode can't use --context");
    if (!args.chunk) args.chunk = 100000;
    if (!args.streams) args.streams = 2;
  } else if (args.chunk || args.streams) {
    throw std::invalid_argument("--chunk and --streams need --context");
  }
  return args;
}

template <typename Version>
Version find_version(const std::map<std::string, Version>& versions, const std::string& name) {
  const auto found = versions.find(name);
  if (found == versions.end()) throw std::invalid_argument("unknown version '" + name + "'");
  return found->second;
}

// Builds the inputs and returns a function that does one timed run.
std::function<Timing()> make_run(const Args& a) {
  std::shared_ptr<GpuContext> context;
  if (a.context) context = std::make_shared<GpuContext>(a.chunk, a.streams);
  if (a.mode == "iv") {
    const IvVersion v = find_version(kIvVersions, a.version);
    return [=, in = make_iv_workload(a.n, a.steps), out = std::vector<IvResult>(a.n)]() mutable {
      if (context) return context->solve_iv(v, in.data(), out.data(), a.n, a.steps);
      return solve_iv_batch(v, in.data(), out.data(), a.n, a.steps);
    };
  }
  if (a.mode == "price") {
    const PriceVersion v = find_version(kPriceVersions, a.version);
    return [=, in = make_price_workload(a.n), out = std::vector<float>(a.n)]() mutable {
      if (context) return context->price(v, in.data(), out.data(), a.n, a.steps);
      return price_batch(v, in.data(), out.data(), a.n, a.steps);
    };
  }
  if (a.mode == "cpu") {
    if (a.version != "fast") throw std::invalid_argument("cpu mode only has version 'fast'");
    return [=, in = make_price_workload(a.n), out = std::vector<float>(a.n)]() mutable {
      const auto start = Clock::now();
      price_cpu_fast(in.data(), out.data(), a.n, a.steps, a.threads);
      const double ms = ms_since(start);
      return Timing{ms, ms};
    };
  }
  throw std::invalid_argument("unknown mode '" + a.mode + "'");
}

Summary summarize(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  return {(values[(n - 1) / 2] + values[n / 2]) / 2, values.front(), values.back()};
}

std::string gpu_name() {
  cudaDeviceProp properties;
  check_cuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  return properties.name;
}

std::string driver_version() {
  std::string version;
  if (FILE* pipe = popen("nvidia-smi --query-gpu=driver_version --format=csv,noheader", "r")) {
    char line[128];
    if (fgets(line, sizeof line, pipe)) version = line;
    pclose(pipe);
  }
  version.erase(version.find_last_not_of(" \r\n") + 1);
  return version.empty() ? "unknown" : version;
}

std::string cpu_name() {
  std::ifstream info("/proc/cpuinfo");
  for (std::string line; std::getline(info, line);) {
    if (line.rfind("model name", 0) == 0) return line.substr(line.find(':') + 2);
  }
  return "unknown";
}

std::string to_json(const Args& a, const Summary& compute, const Summary& total) {
  char timing[512];
  std::snprintf(timing, sizeof timing,
                "\"compute_ms\": {\"median\": %.4f, \"min\": %.4f, \"max\": %.4f}, "
                "\"end_to_end_ms\": {\"median\": %.4f, \"min\": %.4f, \"max\": %.4f}",
                compute.median, compute.min, compute.max, total.median, total.min, total.max);
  const std::string cuda = std::to_string(CUDART_VERSION / 1000) + "." +
                           std::to_string(CUDART_VERSION % 1000 / 10);
  const std::string context =
      a.context ? "{\"chunk\": " + std::to_string(a.chunk) +
                      ", \"streams\": " + std::to_string(a.streams) + "}"
                : "null";
  return "{\"gpu\": \"" + gpu_name() + "\", \"driver\": \"" + driver_version() +
         "\", \"cuda\": \"" + cuda + "\", \"cpu\": \"" + cpu_name() +
         "\", \"cpu_threads\": " + std::to_string(a.threads) + ", \"mode\": \"" + a.mode +
         "\", \"version\": \"" + a.version + "\", \"steps\": " + std::to_string(a.steps) +
         ", \"n\": " + std::to_string(a.n) + ", \"runs\": " + std::to_string(a.runs) +
         ", \"context\": " + context + ", " + timing + "}\n";
}

void run_benchmark(const Args& args) {
  std::function<Timing()> run;
  {
    Range range("setup");
    run = make_run(args);
  }
  {
    // An idle GPU lowers its clocks, so one short run isn't enough to warm it up.
    Range range("warmup");
    const auto start = Clock::now();
    do {
      run();
    } while (ms_since(start) < 1000);
  }
  std::vector<double> compute, total;
  {
    Range range("measured");
    for (int i = 0; i < args.runs; ++i) {
      const Timing t = run();
      compute.push_back(t.compute_ms);
      total.push_back(t.end_to_end_ms);
    }
  }

  const Summary c = summarize(compute), t = summarize(total);
  std::printf("%s %s, %d steps, %d options: compute %.3f ms (%.0f/s), end to end %.3f ms (%.0f/s)\n",
              args.mode.c_str(), args.version.c_str(), args.steps, args.n, c.median,
              args.n / c.median * 1000, t.median, args.n / t.median * 1000);
  if (!args.json.empty()) {
    std::ofstream file(args.json);
    file << to_json(args, c, t);
    if (!file.flush()) throw std::runtime_error("could not write " + args.json);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run_benchmark(parse(argc, argv));
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr,
                 "%s\n"
                 "usage: bench [--mode price|iv|cpu] [--version NAME] [--steps 100|500|1000]\n"
                 "             [--n COUNT] [--runs COUNT] [--threads COUNT] [--json PATH]\n"
                 "             [--context [--chunk SIZE] [--streams COUNT]]\n"
                 "versions: price: original v0 v1 v2 v3; iv: bisectv0 bisectbest v4; cpu: fast\n",
                 e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
