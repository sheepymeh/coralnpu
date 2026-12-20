#include "sw/opt/transformer/rms_norm.h"

#include <cmath>

namespace coralnpu_v2::opt::transformer {

void RmsNorm(const float *__restrict x, float *__restrict y, int n, const float *__restrict weight,
             float epsilon) {
  float squares = 0;
  for (int i = 0; i < n; ++i)
    squares += x[i] * x[i];
  const float inverse = 1.0f / std::sqrt(squares / n + epsilon);
  for (int i = 0; i < n; ++i)
    y[i] = x[i] * inverse * weight[i];
}

}  // namespace coralnpu_v2::opt::transformer
