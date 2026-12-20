#include "sw/opt/transformer/dot.h"

#include <riscv_vector.h>

namespace coralnpu_v2::opt::transformer {

int32_t Dot(const int8_t *a, const int8_t *b, uint32_t n) {
  const size_t vlmax = __riscv_vsetvlmax_e32m8();
  vint32m8_t sum     = __riscv_vmv_v_x_i32m8(0, vlmax);
  for (size_t i = 0, vl; i < n; i += vl) {
    vl = __riscv_vsetvl_e8m2(n - i);
    const vint16m4_t products =
        __riscv_vwmul_vv_i16m4(__riscv_vle8_v_i8m2(a + i, vl), __riscv_vle8_v_i8m2(b + i, vl), vl);
    // Tail undisturbed keeps the lanes past a short last strip
    sum = __riscv_vwadd_wv_i32m8_tu(sum, sum, products, vl);
  }
  return __riscv_vmv_x_s_i32m1_i32(
      __riscv_vredsum_vs_i32m8_i32m1(sum, __riscv_vmv_s_x_i32m1(0, 1), vlmax));
}

}  // namespace coralnpu_v2::opt::transformer
