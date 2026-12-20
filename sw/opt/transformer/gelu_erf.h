#ifndef SW_OPT_TRANSFORMER_GELU_ERF_H_
#define SW_OPT_TRANSFORMER_GELU_ERF_H_

namespace coralnpu_v2::opt::transformer {

// x * Phi(x), absolute error below 5e-7
void GeluErf(float *x, int n);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_GELU_ERF_H_
