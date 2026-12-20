#ifndef SW_OPT_TRANSFORMER_GELU_ERF_H_
#define SW_OPT_TRANSFORMER_GELU_ERF_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// x * Phi(x), absolute error of Phi below 5e-7
void GeluErf(float *x, uint32_t n);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_GELU_ERF_H_
