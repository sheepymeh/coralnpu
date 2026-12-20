#ifndef SW_OPT_TRANSFORMER_DEQUANTIZE_H_
#define SW_OPT_TRANSFORMER_DEQUANTIZE_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// x = q * scale, or x += q * scale
void Dequantize(const int8_t *q, float scale, float *x, uint32_t n, bool add = false);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_DEQUANTIZE_H_
