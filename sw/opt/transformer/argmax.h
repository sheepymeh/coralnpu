#ifndef SW_OPT_TRANSFORMER_ARGMAX_H_
#define SW_OPT_TRANSFORMER_ARGMAX_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// First index of the largest value
uint32_t Argmax(const float *x, uint32_t n);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_ARGMAX_H_
