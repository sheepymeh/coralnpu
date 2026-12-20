// Float helpers for kernel tests
#ifndef SW_OPT_TEST_FLOAT_UTIL_H_
#define SW_OPT_TEST_FLOAT_UTIL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "sw/opt/test/test_util.h"

// Largest vector of any test
constexpr uint32_t kMaxSize = 4096;

// Uniform in [-range, range)
inline float Float(Rng &rng, float range) {
  return range * static_cast<float>(static_cast<int32_t>(rng.Next())) / 2147483648.0f;
}

inline void Fill(Rng &rng, float *values, uint32_t n, float range) {
  for (uint32_t i = 0; i < n; ++i)
    values[i] = Float(rng, range);
}

// Hand-picked values into the start of values, returns their count
template <size_t N>
uint32_t Assign(float *values, const float (&picked)[N]) {
  std::copy(picked, picked + N, values);
  return N;
}

// Logs ok, or the first few elements beyond tolerance relative to max(1, |reference|), 0 for exact
// results, returns 1 on any mismatch
template <typename T>
int Compare(const T *actual, const double *reference, uint32_t n, double tolerance = 0) {
  int mismatches = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const double error = std::fabs(static_cast<double>(actual[i]) - reference[i]);
    if (!(error <= tolerance * std::max(1.0, std::fabs(reference[i])))) {
      if (mismatches < 3)
        Log("[%lu] %g != %g ", static_cast<unsigned long>(i), static_cast<double>(actual[i]),
            reference[i]);
      ++mismatches;
    }
  }
  Log(mismatches ? "FAIL %d\n" : "ok\n", mismatches);
  return mismatches ? 1 : 0;
}

#endif  // SW_OPT_TEST_FLOAT_UTIL_H_
