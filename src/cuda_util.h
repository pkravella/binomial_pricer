#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

inline void check_cuda(cudaError_t error, const char* action) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(error));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t n) : bytes_(n * sizeof(T)) {
    check_cuda(cudaMalloc(&data_, bytes_), "cudaMalloc");
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* get() { return data_; }
  void copy_from(const T* host) {
    check_cuda(cudaMemcpy(data_, host, bytes_, cudaMemcpyHostToDevice), "copy to GPU");
  }
  void copy_to(T* host) const {
    check_cuda(cudaMemcpy(host, data_, bytes_, cudaMemcpyDeviceToHost), "copy from GPU");
  }

 private:
  size_t bytes_;
  T* data_ = nullptr;
};

// Host memory that can't be paged out, which lets copies run in the background.
class PinnedBuffer {
 public:
  explicit PinnedBuffer(size_t bytes) {
    check_cuda(cudaHostAlloc(&data_, bytes, cudaHostAllocDefault), "cudaHostAlloc");
  }
  ~PinnedBuffer() { cudaFreeHost(data_); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  void* get() { return data_; }

 private:
  void* data_ = nullptr;
};

class GpuStream {
 public:
  GpuStream() { check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate"); }
  ~GpuStream() { cudaStreamDestroy(stream_); }
  GpuStream(const GpuStream&) = delete;
  GpuStream& operator=(const GpuStream&) = delete;

  cudaStream_t get() const { return stream_; }
  void wait() { check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }

 private:
  cudaStream_t stream_;
};

class GpuEvent {
 public:
  GpuEvent() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
  ~GpuEvent() { cudaEventDestroy(event_); }
  GpuEvent(const GpuEvent&) = delete;
  GpuEvent& operator=(const GpuEvent&) = delete;

  void record(cudaStream_t stream = 0) {
    check_cuda(cudaEventRecord(event_, stream), "cudaEventRecord");
  }
  void wait() { check_cuda(cudaEventSynchronize(event_), "cudaEventSynchronize"); }
  double ms_since(const GpuEvent& start) const {
    float ms = 0;
    check_cuda(cudaEventElapsedTime(&ms, start.event_, event_), "cudaEventElapsedTime");
    return ms;
  }

 private:
  cudaEvent_t event_;
};
