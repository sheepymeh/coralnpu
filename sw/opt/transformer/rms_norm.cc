#include "sw/opt/transformer/rms_norm.h"

#include <riscv_vector.h>

#include <cmath>

namespace coralnpu_v2::opt::transformer {

void RmsNorm(const float *x, float *y, uint32_t n, const float *weight, float epsilon) {
  // Lane sums reduced once, tail undisturbed keeps the lanes past a short last strip
  const size_t vlmax   = __riscv_vsetvlmax_e32m8();
  vfloat32m8_t squares = __riscv_vfmv_v_f_f32m8(0, vlmax);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl                   = __riscv_vsetvl_e32m8(n - i);
    const vfloat32m8_t v = __riscv_vle32_v_f32m8(x + i, vl);
    squares              = __riscv_vfmacc_vv_f32m8_tu(squares, v, v, vl);
  }
  const float sum = __riscv_vfmv_f_s_f32m1_f32(
      __riscv_vfredusum_vs_f32m8_f32m1(squares, __riscv_vfmv_s_f_f32m1(0, 1), vlmax));
  const float inverse = 1.0f / std::sqrt(sum / n + epsilon);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    __riscv_vse32_v_f32m8(y + i,
                          __riscv_vfmul_vv_f32m8(
                              __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), inverse, vl),
                              __riscv_vle32_v_f32m8(weight + i, vl), vl),
                          vl);
  }
}

}  // namespace coralnpu_v2::opt::transformer
