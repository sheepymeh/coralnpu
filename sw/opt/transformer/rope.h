#ifndef SW_OPT_TRANSFORMER_ROPE_H_
#define SW_OPT_TRANSFORMER_ROPE_H_

namespace coralnpu_v2::opt::transformer {

// Rotates pairs (i, i + dim / 2) of each head by angle i, Hugging Face's rotate_half form
void Rope(float *x, int heads, int dim, const float *cos, const float *sin);

}  // namespace coralnpu_v2::opt::transformer

#endif  // SW_OPT_TRANSFORMER_ROPE_H_
