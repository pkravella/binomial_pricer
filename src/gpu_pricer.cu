#include "gpu_pricer.h"

#include <stdexcept>

Timing price_batch(PriceVersion, const Option*, float*, int, int) {
  throw std::invalid_argument("not implemented");
}

Timing solve_iv_batch(IvVersion, const IvQuery*, IvResult*, int, int) {
  throw std::invalid_argument("not implemented");
}
