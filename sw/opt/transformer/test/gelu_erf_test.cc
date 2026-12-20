#include "sw/opt/transformer/gelu_erf.h"

#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::GeluErf;

float x[kMaxSize];
double expected[kMaxSize];

int TestCase(uint32_t n) {
  for (uint32_t i = 0; i < n; ++i)
    expected[i] = 0.5 * x[i] * (1.0 + std::erf(x[i] / std::sqrt(2.0)));
  GeluErf(x, n);
  Log("gelu_erf %lu: ", static_cast<unsigned long>(n));
  return Compare(x, expected, n, 5e-7);
}

}  // namespace

int main() {
  Rng rng(7);
  int failures = 0;
  // 1536 is MiniLM's intermediate width
  for (const uint32_t n : {1u, 33u, 1536u, 4096u}) {
    Fill(rng, x, n, 8);
    failures += TestCase(n);
  }
  // erf saturates past about 4
  failures += TestCase(Assign(x, {-30, -5, -1e-6f, 0, 1e-6f, 5, 30}));
  Log("gelu_erf_test: %d failing cases\n", failures);
  return failures;
}
