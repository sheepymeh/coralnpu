#ifndef SW_OPT_TRANSFORMER_QUANTIZE_H_
#define SW_OPT_TRANSFORMER_QUANTIZE_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// q = round(x * 127 / max|x|), returns scale max|x| / 127
float Quantize(const float *x, int n, int8_t *q);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_QUANTIZE_H_
