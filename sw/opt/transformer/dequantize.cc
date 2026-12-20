#include "sw/opt/transformer/dequantize.h"

namespace coralnpu_v2::opt::transformer {

void Dequantize(const int8_t *__restrict q, float scale, float *__restrict x, int n, bool add) {
  for (int i = 0; i < n; ++i)
    x[i] = add ? x[i] + scale * q[i] : scale * q[i];
}

}  // namespace coralnpu_v2::opt::transformer
