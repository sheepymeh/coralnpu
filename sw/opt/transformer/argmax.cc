#include "sw/opt/transformer/argmax.h"

#include <riscv_vector.h>

namespace coralnpu_v2::opt::transformer {

int Argmax(const float *x, int n) {
  float largest = x[0];
  for (int i = 0; i < n; ++i)
    largest = x[i] > largest ? x[i] : largest;
  // Plain loop with an early exit is vectorized too, but takes 150-480 cycles more per call
  for (int i = 0; i < n;) {
    const size_t vl           = __riscv_vsetvl_e32m8(n - i);
    const vbool4_t is_largest = __riscv_vmfeq(__riscv_vle32_v_f32m8(x + i, vl), largest, vl);
    const long first          = __riscv_vfirst_m_b4(is_largest, vl);
    if (first >= 0)
      return i + first;
    i += vl;
  }
  return 0;
}

}  // namespace coralnpu_v2::opt::transformer
