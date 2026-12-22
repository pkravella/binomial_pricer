#pragma once

#include <vector>

#include "option.h"

// The option mix from the original notebook's benchmark.
std::vector<Option> make_price_workload(int n);

// Prices with a known solution, taken from the same option mix. Options worth
// about the same at any low vol are left out, since their vol can't be recovered.
std::vector<IvQuery> make_iv_workload(int n, int steps);
