#include "sw/opt/transformer/rope.h"

#include <cmath>

namespace coralnpu_v2::opt::transformer {

void Rope(float *x, int heads, int dim, const float *__restrict cos, const float *__restrict sin) {
  const int half = dim / 2;
  for (int head = 0; head < heads; ++head) {
    float *first  = x + head * dim;
    float *second = first + half;
#pragma GCC ivdep  // halves do not overlap
    for (int i = 0; i < half; ++i) {
      const float a = first[i];
      const float b = second[i];
      first[i]      = std::fma(-b, sin[i], a * cos[i]);
      second[i]     = std::fma(a, sin[i], b * cos[i]);
    }
  }
}

}  // namespace coralnpu_v2::opt::transformer
