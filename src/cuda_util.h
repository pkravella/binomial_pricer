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
  explicit DeviceBuffer(int n) : bytes_(n * sizeof(T)) {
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

class GpuEvent {
 public:
  GpuEvent() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
  ~GpuEvent() { cudaEventDestroy(event_); }
  GpuEvent(const GpuEvent&) = delete;
  GpuEvent& operator=(const GpuEvent&) = delete;

  void record() { check_cuda(cudaEventRecord(event_), "cudaEventRecord"); }
  void wait() { check_cuda(cudaEventSynchronize(event_), "cudaEventSynchronize"); }
  double ms_since(const GpuEvent& start) const {
    float ms = 0;
    check_cuda(cudaEventElapsedTime(&ms, start.event_, event_), "cudaEventElapsedTime");
    return ms;
  }

 private:
  cudaEvent_t event_;
};
