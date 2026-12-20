#include "sw/opt/transformer/argmax.h"

#include <riscv_vector.h>

namespace coralnpu_v2::opt::transformer {

uint32_t Argmax(const float *x, uint32_t n) {
  // Lane maxima reduced once, then the first strip holding the largest
  const size_t vlmax  = __riscv_vsetvlmax_e32m8();
  vfloat32m8_t maxima = __riscv_vfmv_v_f_f32m8(x[0], vlmax);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl     = __riscv_vsetvl_e32m8(n - i);
    maxima = __riscv_vfmax_vv_f32m8_tu(maxima, maxima, __riscv_vle32_v_f32m8(x + i, vl), vl);
  }
  const float largest = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredmax_vs_f32m8_f32m1(maxima, __riscv_vfmv_s_f_f32m1(x[0], 1), vlmax));
  for (size_t i = 0, vl; i < n; i += vl) {
    vl               = __riscv_vsetvl_e32m8(n - i);
    const long first = __riscv_vfirst_m_b4(
        __riscv_vmfeq_vf_f32m8_b4(__riscv_vle32_v_f32m8(x + i, vl), largest, vl), vl);
    if (first >= 0)
      return i + first;
  }
  return 0;
}

}  // namespace coralnpu_v2::opt::transformer
