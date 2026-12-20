#include "sw/opt/transformer/quantize.h"

#include <cmath>

namespace coralnpu_v2::opt::transformer {

float Quantize(const float *__restrict x, int n, int8_t *__restrict q) {
  float largest = 0;
  for (int i = 0; i < n; ++i)
    largest = std::fabs(x[i]) > largest ? std::fabs(x[i]) : largest;
  const float inverse = largest > 0 ? 127.0f / largest : 0.0f;
  // Rounds to nearest even, |x * inverse| <= 127 fits int8
  for (int i = 0; i < n; ++i)
    q[i] = __builtin_lrintf(x[i] * inverse);
  return largest / 127.0f;
}

}  // namespace coralnpu_v2::opt::transformer
