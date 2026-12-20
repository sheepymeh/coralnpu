#include "sw/opt/transformer/silu_mul.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::SiluMul;

float gate[kMaxSize];
float up[kMaxSize];
double expected[kMaxSize];

int TestCase(uint32_t n) {
  for (uint32_t i = 0; i < n; ++i)
    expected[i] = gate[i] / (1.0 + std::exp(-static_cast<double>(gate[i]))) * up[i];
  SiluMul(gate, up, n);
  Log("silu_mul %lu: ", static_cast<unsigned long>(n));
  return Compare(gate, expected, n, 1e-5);
}

}  // namespace

int main() {
  Rng rng(5);
  int failures = 0;
  // 768 is stories15M's hidden width
  for (const uint32_t n : {1u, 33u, 768u, 4096u}) {
    Fill(rng, gate, n, 20);
    Fill(rng, up, n, 5);
    failures += TestCase(n);
  }
  // exp(100) overflows float, exp(-100) underflows
  const uint32_t n = Assign(gate, {-100, -88, -1e-6f, 0, 1e-6f, 88, 100});
  std::fill_n(up, n, 1.5f);
  failures += TestCase(n);
  Log("silu_mul_test: %d failing cases\n", failures);
  return failures;
}
