#include "sw/opt/transformer/silu_mul.h"

#include <riscv_vector.h>

#include "sw/opt/transformer/vector_math.h"

namespace coralnpu_v2::opt::transformer {

void SiluMul(float *gate, const float *up, uint32_t n) {
  for (size_t i = 0, vl; i < n; i += vl) {
    vl                   = __riscv_vsetvl_e32m4(n - i);
    const vfloat32m4_t g = __riscv_vle32_v_f32m4(gate + i, vl);
    const vfloat32m4_t one_plus_e =
        __riscv_vfadd_vf_f32m4(ExpF32m4(__riscv_vfneg_v_f32m4(g, vl), vl), 1.0f, vl);
    __riscv_vse32_v_f32m4(
        gate + i,
        __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(g, __riscv_vle32_v_f32m4(up + i, vl), vl),
                               ReciprocalF32m4(one_plus_e, vl), vl),
        vl);
  }
}

}  // namespace coralnpu_v2::opt::transformer
