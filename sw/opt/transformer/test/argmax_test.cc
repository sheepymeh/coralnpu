#include "sw/opt/transformer/argmax.h"

#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::Argmax;

float x[kMaxSize];

// First index of the largest value
int TestCase(uint32_t n) {
  uint32_t best = 0;
  for (uint32_t i = 1; i < n; ++i)
    best = x[i] > x[best] ? i : best;
  const uint32_t actual  = Argmax(x, n);
  const double reference = best;
  Log("argmax %lu: ", static_cast<unsigned long>(n));
  return Compare(&actual, &reference, 1);
}

}  // namespace

int main() {
  Rng rng(8);
  int failures = 0;
  for (const uint32_t n : {1u, 2u, 1000u, 4096u}) {
    Fill(rng, x, n, 10);
    failures += TestCase(n);
  }
  // Equal maxima pick the first
  Fill(rng, x, 100, 1);
  x[20] = x[70] = 5;
  failures += TestCase(100);
  // All negative, then the maximum last
  for (uint32_t i = 0; i < 100; ++i)
    x[i] = -std::fabs(Float(rng, 1)) - 1;
  failures += TestCase(100);
  x[99] = 0;
  failures += TestCase(100);
  Log("argmax_test: %d failing cases\n", failures);
  return failures;
}
