#include "sw/opt/transformer/quantize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::Quantize;

float x[kMaxSize];
int8_t q[kMaxSize];
double expected[kMaxSize];

int TestCase(uint32_t n) {
  float largest = 0;
  for (uint32_t i = 0; i < n; ++i)
    largest = std::max(largest, std::fabs(x[i]));
  const float inverse = largest > 0 ? 127.0f / largest : 0.0f;
  for (uint32_t i = 0; i < n; ++i)
    expected[i] = std::nearbyint(x[i] * inverse);  // rounds to nearest even
  const float scale = Quantize(x, n, q);
  Log("quantize %lu: ", static_cast<unsigned long>(n));
  if (scale != largest / 127.0f) {
    Log("scale %g != %g\n", static_cast<double>(scale), static_cast<double>(largest / 127.0f));
    return 1;
  }
  return Compare(q, expected, n);
}

}  // namespace

int main() {
  Rng rng(1);
  int failures = 0;
  // e32m8 strips hold 32 at VLEN 128, 31-33 cover short, single and short last strips
  // 288 and 768 are stories15M and MiniLM widths
  for (const uint32_t n : {1u, 31u, 32u, 33u, 288u, 768u, 4096u}) {
    Fill(rng, x, n, 50);
    failures += TestCase(n);
  }
  // Largest magnitude negative and in the short last strip
  Fill(rng, x, 70, 1);
  x[69] = -3;
  failures += TestCase(70);
  // Scale 0
  std::fill_n(x, 40, 0.0f);
  failures += TestCase(40);
  // 127 makes the multiplier 1, so the rest are rounding ties
  failures += TestCase(Assign(x, {127, 2.5f, 3.5f, -2.5f, -0.5f, 0.5f, 1.5f, -126.5f}));
  for (int i = 0; i < 20; ++i) {
    const uint32_t n = rng.Uniform(1, kMaxSize);
    Fill(rng, x, n, 1000);
    failures += TestCase(n);
  }
  Log("quantize_test: %d failing cases\n", failures);
  return failures;
}
