#include "sw/opt/transformer/layer_norm.h"

#include <riscv_vector.h>

#include <cmath>

namespace coralnpu_v2::opt::transformer {

void LayerNorm(const float *x, float *y, uint32_t n, const float *gamma, const float *beta,
               float epsilon) {
  // Lane sums reduced once, tail undisturbed keeps the lanes past a short last strip
  const size_t vlmax = __riscv_vsetvlmax_e32m8();
  vfloat32m8_t sums  = __riscv_vfmv_v_f_f32m8(0, vlmax);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl   = __riscv_vsetvl_e32m8(n - i);
    sums = __riscv_vfadd_vv_f32m8_tu(sums, sums, __riscv_vle32_v_f32m8(x + i, vl), vl);
  }
  const vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0, 1);
  const float mean =
      __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(sums, zero, vlmax)) / n;
  vfloat32m8_t squares = __riscv_vfmv_v_f_f32m8(0, vlmax);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    const vfloat32m8_t centered =
        __riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), mean, vl);
    squares = __riscv_vfmacc_vv_f32m8_tu(squares, centered, centered, vl);
  }
  const float variance =
      __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(squares, zero, vlmax)) / n;
  const float inverse = 1.0f / std::sqrt(variance + epsilon);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl                            = __riscv_vsetvl_e32m8(n - i);
    const vfloat32m8_t normalized = __riscv_vfmul_vf_f32m8(
        __riscv_vfsub_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), mean, vl), inverse, vl);
    __riscv_vse32_v_f32m8(y + i,
                          __riscv_vfmacc_vv_f32m8(__riscv_vle32_v_f32m8(beta + i, vl), normalized,
                                                  __riscv_vle32_v_f32m8(gamma + i, vl), vl),
                          vl);
  }
}

}  // namespace coralnpu_v2::opt::transformer
