#pragma once

#include <cuda_runtime.h>

#include "gpu_pricer.h"

// Starts a kernel on n items already in GPU memory and returns without waiting.
template <typename In, typename Out>
using Launch = void (*)(const In* in, Out* out, int n, cudaStream_t stream);

// Throw std::invalid_argument for an unsupported version or step count.
Launch<Option, float> find_price_launch(PriceVersion v, int steps);
Launch<IvQuery, IvResult> find_iv_launch(IvVersion v, int steps);

void check_count(int n);
