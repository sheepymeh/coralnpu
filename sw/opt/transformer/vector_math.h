// Float math on RVV register groups
#ifndef SW_OPT_TRANSFORMER_VECTOR_MATH_H_
#define SW_OPT_TRANSFORMER_VECTOR_MATH_H_

#include <riscv_vector.h>

#include <cstddef>

namespace coralnpu_v2::opt::transformer {

// c[0] x^(N-1) + ... + c[N-1] by Horner's rule
// Coefficients as scalar operands, broadcasting them would take register groups
template <size_t N>
inline vfloat32m4_t Polynomial(vfloat32m4_t x, const float (&c)[N], size_t vl) {
  vfloat32m4_t p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(x, c[0], vl), c[1], vl);
  for (size_t j = 2; j < N; ++j)
    p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, x, vl), c[j], vl);
  return p;
}

// e^x to about 1 ulp, Cephes expf
// x clamped so 2^k stays a normal float
inline vfloat32m4_t ExpF32m4(vfloat32m4_t x, size_t vl) {
  x = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(x, -87.3f, vl), 88.3f, vl);
  // x = k ln2 + r, k rounded to nearest so |r| <= ln2 / 2
  // ln2 split in two so k ln2 loses no bits
  const vint32m4_t k = __riscv_vfcvt_x_f_v_i32m4(__riscv_vfmul_vf_f32m4(x, 1.44269504f, vl), vl);
  const vfloat32m4_t k_float = __riscv_vfcvt_f_x_v_f32m4(k, vl);
  vfloat32m4_t r             = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, k_float, vl);
  r                          = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, k_float, vl);
  // e^r = 1 + r + r^2 p(r)
  const vfloat32m4_t p   = Polynomial(r,
                                      {1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f,
                                       4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f},
                                      vl);
  const vfloat32m4_t e_r = __riscv_vfadd_vf_f32m4(
      __riscv_vfmacc_vv_f32m4(r, __riscv_vfmul_vv_f32m4(r, r, vl), p, vl), 1.0f, vl);
  // 2^k from its exponent bits
  const vfloat32m4_t two_k = __riscv_vreinterpret_v_i32m4_f32m4(
      __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(k, 127, vl), 23, vl));
  return __riscv_vfmul_vv_f32m4(e_r, two_k, vl);
}

// 1 / d, the 7-bit estimate refined by two Newton steps to float precision
inline vfloat32m4_t ReciprocalF32m4(vfloat32m4_t d, size_t vl) {
  vfloat32m4_t y = __riscv_vfrec7_v_f32m4(d, vl);
  for (int step = 0; step < 2; ++step)
    y = __riscv_vfmul_vv_f32m4(
        y, __riscv_vfrsub_vf_f32m4(__riscv_vfmul_vv_f32m4(d, y, vl), 2.0f, vl), vl);
  return y;
}

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_VECTOR_MATH_H_
