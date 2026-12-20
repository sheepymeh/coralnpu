#include "sw/opt/transformer/silu_mul.h"

#include "sw/opt/transformer/vector_math.h"

namespace coralnpu_v2::opt::transformer {

void SiluMul(float *__restrict gate, const float *__restrict up, int n) {
  for (int i = 0; i < n; ++i) {
    // On its own so that up is loaded after it, there are too few registers for both
    const float sigmoid = ReciprocalF32(1.0f + ExpF32(-gate[i]));
    gate[i] *= up[i] * sigmoid;
  }
}

}  // namespace coralnpu_v2::opt::transformer
