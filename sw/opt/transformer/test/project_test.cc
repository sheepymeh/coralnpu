#include "sw/opt/transformer/project.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::LinearWeights;
using coralnpu_v2::opt::transformer::Project;

constexpr int kMaxRows = 33, kMaxCols = 130;

int8_t x[65536];
alignas(16) int8_t weights[65536];
float x_scales[kMaxRows];
float scales[kMaxCols];
float bias[kMaxCols];
float y[kMaxRows * 2 * kMaxCols];
double expected[kMaxRows * 2 * kMaxCols];

// On the current x and weights. Columns between cols and y_stride must stay untouched
int TestCase(Rng &rng, int rows, int depth, int cols, int y_stride, bool has_bias) {
  Fill(rng, x_scales, rows, 0.1f);
  Fill(rng, scales, cols, 0.1f);
  Fill(rng, bias, cols, 10);
  const int size = rows * y_stride;
  std::fill_n(y, size, -1.0f);
  std::fill_n(expected, size, -1.0);
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const int8_t *group = weights + col / 16 * 16 * depth;
      int32_t sum         = 0;
      for (int k = 0; k < depth; ++k) {
        sum += x[row * depth + k] * group[k * 16 + col % 16];
      }
      expected[row * y_stride + col] = std::fmaf(
          static_cast<float>(sum), scales[col] * x_scales[row], has_bias ? bias[col] : 0.0f);
    }
  }
  const LinearWeights w = {weights, scales, has_bias ? bias : nullptr, depth, cols};
  Project(x, x_scales, rows, w, y, y_stride);
  Log("%dx%dx%d stride %d bias %d: ", rows, depth, cols, y_stride, has_bias);
  return Compare(y, expected, size);
}

}  // namespace

int main() {
  Rng rng(13);
  int failures = 0;
  for (int8_t &value : x) {
    value = rng.Int8();
  }
  for (int8_t &value : weights) {
    value = static_cast<int8_t>(rng.Uniform(-127, 127));
  }
  // {rows, depth, cols} around groups of 16 columns and VME blocks of 16 x 64 and 32 x 32
  const int shapes[][3] = {{1, 8, 1},   {1, 8, 64},   {1, 16, 130},  {16, 8, 65},  {17, 8, 16},
                           {32, 8, 32}, {33, 24, 33}, {1, 2048, 32}, {2, 1024, 48}};
  for (const auto &[rows, depth, cols] : shapes) {
    failures += TestCase(rng, rows, depth, cols, cols, false);
    failures += TestCase(rng, rows, depth, cols, cols + 7, true);
  }
  for (int rows = 1; rows <= kMaxRows; ++rows) {
    const int cols = rng.Uniform(1, kMaxCols);
    failures +=
        TestCase(rng, rows, 8 * rng.Uniform(1, 8), cols, cols + rng.Uniform(0, 20), rows % 2);
  }
  // Largest products of both signs
  std::fill_n(x, sizeof(x), -128);
  for (const int8_t extreme : {-127, 127}) {
    std::fill_n(weights, sizeof(weights), extreme);
    failures += TestCase(rng, 3, 2048, 32, 32, true);
  }
  Log("project_test: %d failing cases\n", failures);
  return failures;
}
