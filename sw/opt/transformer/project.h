#ifndef SW_OPT_TRANSFORMER_PROJECT_H_
#define SW_OPT_TRANSFORMER_PROJECT_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// int8 weights [cols][depth] of a linear layer, float scale and bias per column. bias may be null
// Values are stored as [ceil(cols / 16)][depth][16], depth is a multiple of 8
struct LinearWeights {
  const int8_t *values;
  const float *scales;
  const float *bias;
  int depth, cols;
};

// y = x w^T with x [rows][depth] int8 with a scale per row, and y [rows][y_stride] float
// Weights are at least -127
void Project(const int8_t *x, const float *x_scales, int rows, LinearWeights w, float *y,
             int y_stride);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_PROJECT_H_
