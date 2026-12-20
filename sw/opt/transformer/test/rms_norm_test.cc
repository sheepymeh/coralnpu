#include "sw/opt/transformer/rms_norm.h"

#include <algorithm>
#include <cmath>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::RmsNorm;

// Llama's epsilon
constexpr float kEpsilon = 1e-5f;

float x[kMaxSize];
float y[kMaxSize];
float weight[kMaxSize];
double expected[kMaxSize];

int TestCase(int n) {
  double mean_square = 0;
  for (int i = 0; i < n; ++i) {
    mean_square += static_cast<double>(x[i]) * x[i];
  }
  mean_square /= n;
  const double inverse = 1.0 / std::sqrt(mean_square + kEpsilon);
  for (int i = 0; i < n; ++i) {
    expected[i] = x[i] * inverse * weight[i];
  }
  RmsNorm(x, y, n, weight, kEpsilon);
  Log("rms_norm %d: ", n);
  return Compare(y, expected, n, 1e-5);
}

}  // namespace

int main() {
  Rng rng(9);
  int failures = 0;
  // 288 and 2048 are stories15M and TinyLlama widths, 33 leaves a short last strip
  for (const int n : {1, 33, 288, 2048, 4096}) {
    Fill(rng, x, n, 3);
    Fill(rng, weight, n, 2);
    failures += TestCase(n);
  }
  // Zero input leaves only epsilon, output is 0
  std::fill_n(x, 64, 0.0f);
  failures += TestCase(64);
  // Values far below sqrt(epsilon) are scaled by 1 / sqrt(epsilon)
  Fill(rng, x, 100, 1e-5f);
  failures += TestCase(100);
  Log("rms_norm_test: %d failing cases\n", failures);
  return failures;
}
