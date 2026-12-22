#pragma once

struct Option {
  float S0, K, T, r, sigma;
  int is_call;
};

struct IvQuery {
  float S0, K, T, r, market_price;
  int is_call;
};

enum class IvStatus : int { Solved, BelowRange, AboveRange, NotConverged, InvalidInput };

struct IvResult {
  float sigma;
  IvStatus status;
  int tree_evals;
};
