#include "sw/opt/transformer/gelu_erf.h"

#include <riscv_vector.h>

#include "sw/opt/transformer/vector_math.h"

namespace coralnpu_v2::opt::transformer {

// Phi from erfc(|x| / sqrt 2) by Abramowitz and Stegun 7.1.26
// erfc directly, 1 + erf cancels for negative x
void GeluErf(float *x, uint32_t n) {
  for (size_t i = 0, vl; i < n; i += vl) {
    vl                   = __riscv_vsetvl_e32m4(n - i);
    const vfloat32m4_t v = __riscv_vle32_v_f32m4(x + i, vl);
    const vfloat32m4_t z = __riscv_vfmul_vf_f32m4(__riscv_vfabs_v_f32m4(v, vl), 0.70710678f, vl);
    const vfloat32m4_t t = ReciprocalF32m4(
        __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(z, 0.3275911f, vl), 1.0f, vl), vl);
    const vfloat32m4_t poly =
        Polynomial(t, {1.061405429f, -1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f}, vl);
    const vfloat32m4_t erfc = __riscv_vfmul_vv_f32m4(
        __riscv_vfmul_vv_f32m4(poly, t, vl),
        ExpF32m4(__riscv_vfneg_v_f32m4(__riscv_vfmul_vv_f32m4(z, z, vl), vl), vl), vl);
    // Phi(x) = erfc / 2 for negative x, 1 - erfc / 2 otherwise
    const vfloat32m4_t half = __riscv_vfmul_vf_f32m4(erfc, 0.5f, vl);
    const vfloat32m4_t phi = __riscv_vmerge_vvm_f32m4(__riscv_vfrsub_vf_f32m4(half, 1.0f, vl), half,
                                                      __riscv_vmflt_vf_f32m4_b8(v, 0, vl), vl);
    __riscv_vse32_v_f32m4(x + i, __riscv_vfmul_vv_f32m4(v, phi, vl), vl);
  }
}

}  // namespace coralnpu_v2::opt::transformer
