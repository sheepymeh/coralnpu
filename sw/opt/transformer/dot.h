#ifndef SW_OPT_TRANSFORMER_DOT_H_
#define SW_OPT_TRANSFORMER_DOT_H_

#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// int8 dot product, products are exact in int16
int32_t Dot(const int8_t *a, const int8_t *b, uint32_t n);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_DOT_H_
