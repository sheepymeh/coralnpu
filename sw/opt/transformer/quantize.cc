#include "sw/opt/transformer/quantize.h"

#include <riscv_vector.h>

namespace coralnpu_v2::opt::transformer {

float Quantize(const float *x, uint32_t n, int8_t *q) {
  // Lane maxima reduced once, tail undisturbed keeps the lanes past a short last strip
  const size_t vlmax  = __riscv_vsetvlmax_e32m8();
  vfloat32m8_t maxima = __riscv_vfmv_v_f_f32m8(0, vlmax);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl     = __riscv_vsetvl_e32m8(n - i);
    maxima = __riscv_vfmax_vv_f32m8_tu(
        maxima, maxima, __riscv_vfabs_v_f32m8(__riscv_vle32_v_f32m8(x + i, vl), vl), vl);
  }
  const float largest = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredmax_vs_f32m8_f32m1(maxima, __riscv_vfmv_s_f_f32m1(0, 1), vlmax));
  const float inverse = largest > 0 ? 127.0f / largest : 0.0f;
  for (size_t i = 0, vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    // Rounds to nearest even, |x * inverse| <= 127 fits int8
    const vint16m4_t q16 = __riscv_vfncvt_x_f_w_i16m4(
        __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), inverse, vl), vl);
    __riscv_vse8_v_i8m2(q + i, __riscv_vncvt_x_x_w_i8m2(q16, vl), vl);
  }
  return largest / 127.0f;
}

}  // namespace coralnpu_v2::opt::transformer
