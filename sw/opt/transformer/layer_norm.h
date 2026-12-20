#ifndef SW_OPT_TRANSFORMER_LAYER_NORM_H_
#define SW_OPT_TRANSFORMER_LAYER_NORM_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// y = (x - mean) / sqrt(variance + epsilon) * gamma + beta
void LayerNorm(const float *x, float *y, uint32_t n, const float *gamma, const float *beta,
               float epsilon);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_LAYER_NORM_H_
