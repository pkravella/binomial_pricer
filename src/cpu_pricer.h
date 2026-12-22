#pragma once

#include "option.h"

// What the option is worth if the stock grows at the risk-free rate with no
// volatility, allowing early exercise.
double price_no_vol(const Option& o);

// Double-precision American CRR tree. Slow and simple: the answer key.
double price_reference(const Option& o, int steps);
void price_reference_batch(const Option* in, double* out, int n, int steps, int threads);

// Single-precision, vectorized, multi-threaded CPU baseline.
void price_cpu_fast(const Option* in, float* out, int n, int steps, int threads);
