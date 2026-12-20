#include "sw/opt/transformer/layer_norm.h"

#include <algorithm>
#include <cmath>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::LayerNorm;

// BERT's epsilon
constexpr float kEpsilon = 1e-12f;

float x[kMaxSize];
float y[kMaxSize];
float gamma[kMaxSize];
float beta[kMaxSize];
double expected[kMaxSize];

int TestCase(Rng &rng, int n) {
  Fill(rng, gamma, n, 2);
  Fill(rng, beta, n, 1);
  double mean = 0;
  for (int i = 0; i < n; ++i) {
    mean += x[i];
  }
  mean /= n;
  double variance = 0;
  for (int i = 0; i < n; ++i) {
    variance += (x[i] - mean) * (x[i] - mean);
  }
  const double inverse = 1.0 / std::sqrt(variance / n + kEpsilon);
  for (int i = 0; i < n; ++i) {
    expected[i] = (x[i] - mean) * inverse * gamma[i] + beta[i];
  }
  LayerNorm(x, y, n, gamma, beta, kEpsilon);
  Log("layer_norm %d: ", n);
  return Compare(y, expected, n, 5e-7);
}

}  // namespace

int main() {
  Rng rng(6);
  int failures = 0;
  // bert_tiny and MiniLM hidden sizes, odd size and nonzero means
  for (const int n : {33, 128, 384, 4096}) {
    Fill(rng, x, n, 3);
    const float mean = rng.Uniform(-2, 2);
    for (int i = 0; i < n; ++i) {
      x[i] += mean;
    }
    failures += TestCase(rng, n);
  }
  // Variance below epsilon
  Fill(rng, x, 100, 1e-6f);
  failures += TestCase(rng, 100);
  // Zero variance leaves only epsilon, output is beta only if x - mean is exactly 0
  std::fill_n(x, 64, 1.25f);
  failures += TestCase(rng, 64);
  // Same with sums that round
  std::fill_n(x, 384, 10.1f);
  failures += TestCase(rng, 128) + TestCase(rng, 384);
  x[0] = 7;
  failures += TestCase(rng, 1);
  Log("layer_norm_test: %d failing cases\n", failures);
  return failures;
}
