#ifndef SW_OPT_TRANSFORMER_LAYER_NORM_H_
#define SW_OPT_TRANSFORMER_LAYER_NORM_H_

namespace coralnpu_v2::opt::transformer {

// y = (x - mean) / sqrt(variance + epsilon) * gamma + beta, y does not overlap the inputs
void LayerNorm(const float *x, float *y, int n, const float *gamma, const float *beta,
               float epsilon);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_LAYER_NORM_H_
