#include "sw/opt/transformer/dequantize.h"

#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::Dequantize;

int8_t q[kMaxSize];
float x[kMaxSize];
double expected[kMaxSize];

int TestCase(Rng &rng, int n, bool add) {
  const float scale = Float(rng, 0.1f);
  for (int i = 0; i < n; ++i) {
    q[i] = rng.Int8();
    x[i] = Float(rng, 10);
    // Kernel multiplies and adds in one fused step
    expected[i] = add ? std::fmaf(scale, q[i], x[i]) : scale * q[i];
  }
  Dequantize(q, scale, x, n, add);
  Log("dequantize %d add %d: ", n, add);
  return Compare(x, expected, n);
}

}  // namespace

int main() {
  Rng rng(2);
  int failures = 0;
  // e8m2 strips hold 32 at VLEN 128, 31-33 cover short, single and short last strips
  for (const int n : {1, 31, 32, 33, 1000, 4096}) {
    failures += TestCase(rng, n, false);
    failures += TestCase(rng, n, true);
  }
  for (int i = 0; i < 20; ++i) {
    failures += TestCase(rng, rng.Uniform(1, kMaxSize), rng.Next() & 1);
  }
  Log("dequantize_test: %d failing cases\n", failures);
  return failures;
}
