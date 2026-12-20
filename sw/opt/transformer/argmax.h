#ifndef SW_OPT_TRANSFORMER_ARGMAX_H_
#define SW_OPT_TRANSFORMER_ARGMAX_H_

namespace coralnpu_v2::opt::transformer {

// First index of the largest value
int Argmax(const float *x, int n);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_ARGMAX_H_
