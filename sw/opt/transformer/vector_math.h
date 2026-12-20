// Float math for loops that the compiler vectorizes
// Loops calling it stay scalar without the flags of VECTORIZE_FLOAT in BUILD
#ifndef SW_OPT_TRANSFORMER_VECTOR_MATH_H_
#define SW_OPT_TRANSFORMER_VECTOR_MATH_H_

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace coralnpu_v2::opt::transformer {

// c[0] x^(N-1) + ... + c[N-1] by Horner's rule
template <size_t N>
inline float Polynomial(float x, const float (&c)[N]) {
  float p = c[0];
  for (size_t j = 1; j < N; ++j)
    p = p * x + c[j];
  return p;
}

// e^x to 3 ulp for |x| < 20, else 6
// x clamped so 2^k and 2^-k stay normal floats
inline float ExpF32(float x) {
  // std::min and std::max would leave branches, which vectorize to compares and masks
  x = std::fmin(std::fmax(x, -87.3f), 87.3f);
  // x = k ln2 + r, k rounded to nearest so |r| <= ln2 / 2
  const int32_t k = std::lrint(x * 1.44269504f);
  const float r   = x - 0.693147182f * k;
  // e^r = 1 + r + r^2 p(r), minimax fit
  const float p = Polynomial(r, {8.31247773e-3f, 4.18905504e-2f, 1.66671157e-1f, 0.499992281f});
  // 2^k from its exponent bits
  return (r * r * p + r + 1.0f) * __builtin_bit_cast(float, (k + 127) << 23);
}

// 1 / d for d > 0, faster than the vector divider
// Negating the exponent bits gives 1 / d to 5%, refined by three Newton steps to float precision
inline float ReciprocalF32(float d) {
  float y = __builtin_bit_cast(float, 0x7ef311c7 - __builtin_bit_cast(int32_t, d));
  for (int step = 0; step < 3; ++step)
    y *= 2.0f - d * y;
  return y;
}

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_VECTOR_MATH_H_
