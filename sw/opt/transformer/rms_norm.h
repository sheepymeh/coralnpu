#ifndef SW_OPT_TRANSFORMER_RMS_NORM_H_
#define SW_OPT_TRANSFORMER_RMS_NORM_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// y = x / sqrt(mean(x^2) + epsilon) * weight, Llama's form
void RmsNorm(const float *x, float *y, uint32_t n, const float *weight, float epsilon);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_RMS_NORM_H_
