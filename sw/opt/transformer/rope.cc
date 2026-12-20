#include "sw/opt/transformer/rope.h"

#include <riscv_vector.h>

namespace coralnpu_v2::opt::transformer {

void Rope(float *x, uint32_t heads, uint32_t dim, const float *cos, const float *sin) {
  const uint32_t half = dim / 2;
  for (uint32_t head = 0; head < heads; ++head) {
    float *first  = x + head * dim;
    float *second = first + half;
    for (size_t i = 0, vl; i < half; i += vl) {
      vl                   = __riscv_vsetvl_e32m4(half - i);
      const vfloat32m4_t a = __riscv_vle32_v_f32m4(first + i, vl);
      const vfloat32m4_t b = __riscv_vle32_v_f32m4(second + i, vl);
      const vfloat32m4_t c = __riscv_vle32_v_f32m4(cos + i, vl);
      const vfloat32m4_t s = __riscv_vle32_v_f32m4(sin + i, vl);
      // a cos - b sin, b cos + a sin
      __riscv_vse32_v_f32m4(
          first + i, __riscv_vfnmsac_vv_f32m4(__riscv_vfmul_vv_f32m4(a, c, vl), b, s, vl), vl);
      __riscv_vse32_v_f32m4(
          second + i, __riscv_vfmacc_vv_f32m4(__riscv_vfmul_vv_f32m4(b, c, vl), a, s, vl), vl);
    }
  }
}

}  // namespace coralnpu_v2::opt::transformer
