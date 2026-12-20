#include "sw/opt/transformer/dot.h"

#include <algorithm>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::Dot;

int8_t a[kMaxSize];
int8_t b[kMaxSize];

int TestCase(uint32_t n) {
  int32_t sum = 0;
  for (uint32_t i = 0; i < n; ++i)
    sum += a[i] * b[i];
  const int32_t actual   = Dot(a, b, n);
  const double reference = sum;
  Log("dot %lu: ", static_cast<unsigned long>(n));
  return Compare(&actual, &reference, 1);
}

int TestRandom(Rng &rng, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    a[i] = rng.Int8();
    b[i] = rng.Int8();
  }
  return TestCase(n);
}

}  // namespace

int main() {
  Rng rng(3);
  int failures = 0;
  // Short last strips after full ones must keep the accumulator lanes they do not reach
  for (const uint32_t n : {1u, 31u, 32u, 33u, 64u, 65u, 288u, 2048u}) {
    failures += TestRandom(rng, n);
  }
  for (int i = 0; i < 20; ++i) {
    failures += TestRandom(rng, rng.Uniform(1, kMaxSize));
  }
  // Largest products, 4096 of them still fit int32
  std::fill_n(a, kMaxSize, -128);
  std::fill_n(b, kMaxSize, -128);
  failures += TestCase(kMaxSize);
  // Most negative product
  std::fill_n(b, kMaxSize, 127);
  failures += TestCase(kMaxSize - 1);
  Log("dot_test: %d failing cases\n", failures);
  return failures;
}
