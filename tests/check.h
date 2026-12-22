#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

#include "option.h"

static int failures = 0;

#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition)) {                                               \
      std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); \
      ++failures;                                                     \
    }                                                                 \
  } while (0)

#define CHECK_NEAR(actual, expected, tolerance)                              \
  do {                                                                       \
    const double a = (actual), e = (expected);                               \
    if (!(std::fabs(a - e) <= (tolerance))) {                                \
      std::printf("%s:%d: %s = %.8f, expected %.8f\n", __FILE__, __LINE__,   \
                  #actual, a, e);                                            \
      ++failures;                                                            \
    }                                                                        \
  } while (0)

static const std::vector<Option> kEdgeCases{
    {600, 575, 0, 0.045f, 0.2f, 1},         // expires today
    {500, 575, 0, 0.045f, 0.2f, 0},
    {500, 575, -0.1f, 0.045f, 0.2f, 0},      // already expired
    {500, 575, 1, 0.045f, 0, 0},            // zero vol
    {575, 575, 1, 0.045f, 1e-4f, 1},        // vol too low for a valid tree
    {575, 575, 1, 0.045f, 1e-4f, 0},
    {575, 575, 1, 0, 0.2f, 1},              // zero rate
    {575, 575, 1, 0, 0.2f, 0},
    {575, 575, 1, -0.01f, 0.2f, 1},         // negative rate
    {575, 575, 1, -0.01f, 0.2f, 0},
};
