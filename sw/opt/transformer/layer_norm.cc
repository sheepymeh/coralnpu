#include "sw/opt/transformer/layer_norm.h"

#include <cmath>

namespace coralnpu_v2::opt::transformer {

void LayerNorm(const float *__restrict x, float *__restrict y, int n, const float *__restrict gamma,
               const float *__restrict beta, float epsilon) {
  float sum = 0;
  for (int i = 0; i < n; ++i)
    sum += x[i];
  float mean    = sum / n;
  float squares = 0;
  for (int i = 0; i < n; ++i)
    squares += (x[i] - mean) * (x[i] - mean);
  // If values are nearly equal, x - mean is mostly the rounding error of mean
  if (squares < 1e-10f * n * mean * mean) {
    float rest = 0;
    for (int i = 0; i < n; ++i)
      rest += x[i] - mean;
    mean += rest / n;
  }
  const float inverse = 1.0f / std::sqrt(squares / n + epsilon);
  for (int i = 0; i < n; ++i)
    y[i] = (x[i] - mean) * inverse * gamma[i] + beta[i];
}

}  // namespace coralnpu_v2::opt::transformer
