#include "sw/opt/transformer/rope.h"

#include <cmath>
#include <cstdint>

#include "sw/opt/test/float_util.h"

namespace {

using coralnpu_v2::opt::transformer::Rope;

float x[kMaxSize];
float cos_table[kMaxSize / 2];
float sin_table[kMaxSize / 2];
double expected[kMaxSize];

int TestCase(Rng &rng, uint32_t heads, uint32_t dim) {
  const uint32_t half = dim / 2;
  for (uint32_t i = 0; i < half; ++i) {
    const float angle = Float(rng, 100);
    cos_table[i]      = std::cos(angle);
    sin_table[i]      = std::sin(angle);
  }
  Fill(rng, x, heads * dim, 4);
  for (uint32_t head = 0; head < heads; ++head) {
    const float *first  = x + head * dim;
    const float *second = first + half;
    for (uint32_t i = 0; i < half; ++i) {
      // Kernel fuses the sin product into the cos product's subtraction and addition
      expected[head * dim + i] = std::fmaf(-second[i], sin_table[i], first[i] * cos_table[i]);
      expected[head * dim + half + i] = std::fmaf(first[i], sin_table[i], second[i] * cos_table[i]);
    }
  }
  Rope(x, heads, dim, cos_table, sin_table);
  Log("rope %lu x %lu: ", static_cast<unsigned long>(heads), static_cast<unsigned long>(dim));
  return Compare(x, expected, heads * dim);
}

}  // namespace

int main() {
  Rng rng(4);
  int failures = 0;
  // e32m4 strips hold 16 at VLEN 128, halves of 1, 17 and 65 leave short strips
  // stories15M heads are 6 x 48, TinyLlama's 32 x 64
  const uint32_t shapes[][2] = {{1, 2}, {6, 48}, {32, 64}, {3, 34}, {2, 130}, {8, 32}};
  for (const auto &shape : shapes) {
    failures += TestCase(rng, shape[0], shape[1]);
  }
  Log("rope_test: %d failing cases\n", failures);
  return failures;
}
