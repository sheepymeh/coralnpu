#include "sw/opt/transformer/dequantize.h"

#include <riscv_vector.h>

namespace coralnpu_v2::opt::transformer {

void Dequantize(const int8_t *q, float scale, float *x, uint32_t n, bool add) {
  for (size_t i = 0, vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e8m2(n - i);
    const vfloat32m8_t qf =
        __riscv_vfwcvt_f_x_v_f32m8(__riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(q + i, vl), vl), vl);
    const vfloat32m8_t y =
        add ? __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(x + i, vl), scale, qf, vl)
            : __riscv_vfmul_vf_f32m8(qf, scale, vl);
    __riscv_vse32_v_f32m8(x + i, y, vl);
  }
}

}  // namespace coralnpu_v2::opt::transformer
