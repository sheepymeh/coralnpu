#ifndef SW_OPT_TRANSFORMER_SILU_MUL_H_
#define SW_OPT_TRANSFORMER_SILU_MUL_H_

namespace coralnpu_v2::opt::transformer {

// gate = silu(gate) * up
void SiluMul(float *gate, const float *up, int n);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_SILU_MUL_H_
