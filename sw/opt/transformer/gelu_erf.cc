#include "sw/opt/transformer/gelu_erf.h"

#include <cmath>

#include "sw/opt/transformer/vector_math.h"

namespace coralnpu_v2::opt::transformer {

// x Phi(x) = max(x, 0) - |x| Phi(-|x|), with a polynomial for ln Phi(-|x|)
// Fit for |x| <= 5, Phi(-|x|) vanishes beyond, clamped before the polynomial rises again
void GeluErf(float *x, int n) {
  for (int i = 0; i < n; ++i) {
    const float a = std::fmin(std::fabs(x[i]), 12.0f);
    const float tail =
        ExpF32(Polynomial(a, {2.40771824e-5f, -5.4193259e-4f, 5.62629197e-3f, -3.70564051e-2f,
                              -3.17973822e-1f, -7.97958374e-1f, -6.93141818e-1f}));
    x[i] = std::fmax(x[i], 0.0f) - a * tail;
  }
}

}  // namespace coralnpu_v2::opt::transformer
