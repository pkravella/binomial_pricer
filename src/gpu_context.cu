#include "gpu_context.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "cuda_util.h"
#include "gpu_launch.h"

namespace {

constexpr size_t kMaxInputSize = std::max(sizeof(Option), sizeof(IvQuery));
constexpr size_t kMaxOutputSize = std::max(sizeof(float), sizeof(IvResult));

int at_least_one(int value, const char* message) {
  if (value < 1) throw std::invalid_argument(message);
  return value;
}

}  // namespace

// One CUDA stream and the buffers for the chunk it's working on.
struct GpuContext::Stream {
  explicit Stream(size_t chunk_size)
      : host_in(chunk_size * kMaxInputSize),
        host_out(chunk_size * kMaxOutputSize),
        device_in(chunk_size * kMaxInputSize),
        device_out(chunk_size * kMaxOutputSize) {}

  GpuStream stream;
  PinnedBuffer host_in, host_out;
  DeviceBuffer<char> device_in, device_out;
  GpuEvent before, after;
};

GpuContext::GpuContext(int chunk_size, int num_streams)
    : chunk_size_(at_least_one(chunk_size, "chunk size must be positive")) {
  at_least_one(num_streams, "stream count must be positive");
  for (int i = 0; i < num_streams; ++i) {
    streams_.push_back(std::make_unique<Stream>(chunk_size));
  }
}

GpuContext::~GpuContext() {
  // A failed call can leave work running that still uses the buffers.
  for (const auto& s : streams_) cudaStreamSynchronize(s->stream.get());
}

template <typename In, typename Out, typename Launch>
Timing GpuContext::run(const In* in, Out* out, int n, Launch launch) {
  if (n == 0) return {0, 0};
  const auto start = std::chrono::steady_clock::now();
  Timing timing{};
  const int num_streams = static_cast<int>(streams_.size());
  const int num_chunks = (n - 1) / chunk_size_ + 1;
  const auto stream_for = [&](int chunk) -> Stream& { return *streams_[chunk % num_streams]; };
  const auto first_item = [&](int chunk) { return static_cast<size_t>(chunk) * chunk_size_; };
  const auto count = [&](int chunk) {
    return static_cast<int>(std::min<size_t>(chunk_size_, n - first_item(chunk)));
  };

  const auto submit = [&](int chunk) {
    Stream& s = stream_for(chunk);
    const cudaStream_t stream = s.stream.get();
    const int items = count(chunk);
    std::memcpy(s.host_in.get(), in + first_item(chunk), items * sizeof(In));
    check_cuda(cudaMemcpyAsync(s.device_in.get(), s.host_in.get(), items * sizeof(In),
                               cudaMemcpyHostToDevice, stream),
               "copy to GPU");
    s.before.record(stream);
    launch(reinterpret_cast<const In*>(s.device_in.get()),
           reinterpret_cast<Out*>(s.device_out.get()), items, stream);
    check_cuda(cudaGetLastError(), "kernel launch");
    s.after.record(stream);
    check_cuda(cudaMemcpyAsync(s.host_out.get(), s.device_out.get(), items * sizeof(Out),
                               cudaMemcpyDeviceToHost, stream),
               "copy from GPU");
  };
  const auto finish = [&](int chunk) {
    Stream& s = stream_for(chunk);
    s.stream.wait();
    timing.compute_ms += s.after.ms_since(s.before);
    std::memcpy(out + first_item(chunk), s.host_out.get(), count(chunk) * sizeof(Out));
  };

  // A failed call can leave work in the streams. Normally they're already idle.
  for (const auto& s : streams_) s->stream.wait();
  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    if (chunk >= num_streams) finish(chunk - num_streams);  // its stream is needed again
    submit(chunk);
  }
  for (int chunk = std::max(0, num_chunks - num_streams); chunk < num_chunks; ++chunk) {
    finish(chunk);
  }

  timing.end_to_end_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
          .count();
  return timing;
}

Timing GpuContext::price(PriceVersion v, const Option* in, float* out, int n, int steps) {
  check_count(n);
  return run(in, out, n, find_price_launch(v, steps));
}

Timing GpuContext::solve_iv(IvVersion v, const IvQuery* in, IvResult* out, int n, int steps) {
  check_count(n);
  return run(in, out, n, find_iv_launch(v, steps));
}
