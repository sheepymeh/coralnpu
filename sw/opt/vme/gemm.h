// Int8 GEMM on the VME: 32x32 output blocks held in the four int32 matrix tiles, requantized
// TFLM-exactly on RVV straight from the tiles
#ifndef SW_OPT_VME_GEMM_H_
#define SW_OPT_VME_GEMM_H_

#include <cstddef>
#include <cstdint>

namespace coralnpu_v2::opt::vme {

constexpr int kBlockRows  = 32;
constexpr int kBlockCols  = 32;
constexpr int kDepthAlign = 8;

constexpr int PaddedDepth(int depth) {
  return (depth + kDepthAlign - 1) / kDepthAlign * kDepthAlign;
}
constexpr int PaddedCols(int cols) { return (cols + kBlockCols - 1) / kBlockCols * kBlockCols; }

// Weights rhs[cols][depth] as GemmBlock reads them, kBlockCols rows (output channels) per block.
// Rows are read in place when depth is a multiple of kDepthAlign, then only a last partial block is
// copied, with zero rows so reads stay inside it. Otherwise all rows are copied with zero padding
struct Rhs {
  const int8_t *rows;
  const int8_t *tail;  // block at full_cols
  int stride;
  int full_cols;  // cols rounded down to kBlockCols

  const int8_t *Block(int n0) const { return n0 < full_cols ? rows + n0 * stride : tail; }
};

// Bytes of the copy PrepareRhs needs, 0 if none
size_t RhsCopyBytes(int cols, int depth);
Rhs PrepareRhs(const int8_t *weights, int cols, int depth, int8_t *copy);

// lhs rows of a block: rows 0-15 from lo and rows 16-31 from hi (null for blocks of at most 16
// rows), `stride` bytes apart. Each row's depth is `runs` runs of run_steps * kDepthAlign
// contiguous bytes, `pitch` bytes apart, so convolutions can read filter windows in place
struct Lhs {
  const int8_t *lo;
  const int8_t *hi;
  int stride;
  int run_steps;
  int runs  = 1;
  int pitch = 0;
};

// lhs x rhs[32][depth]^T into the int32 matrix tiles, where Requantize reads it. rhs rows are
// rhs_stride apart with depth = runs * run_steps * kDepthAlign, rows 16-31 are only read if cols >
// 16. All read rows must be readable for their whole depth. Bytes past the real depth may hold
// anything in one operand if they are zero in the other, extra rows produce columns or rows the
// caller drops
void GemmBlock(const Lhs &lhs, const int8_t *rhs, int rhs_stride, int cols);

// Per output channel requantization. multiplier and shift as in TFLM's per-channel arrays, shift >
// 0 shifts left
struct ChannelParams {
  const int32_t *bias;  // bias + input_offset * sum(weights), from FoldBias
  const int32_t *multiplier;
  const int32_t *shift;
};

// folded[c] = bias[c] + input_offset * sum(weights[c]) for weights[channels][depth], so GEMMs can
// skip the input offset. bias may be null
void FoldBias(const int8_t *weights, int channels, int depth, const int32_t *bias,
              int32_t input_offset, int32_t *folded);

struct OutputStage {
  int32_t offset;
  int32_t activation_min;
  int32_t activation_max;
};

// out[r][c] = requantized block[r][c] + bias for the block GemmBlock left in the tiles, r < rows
// and c < cols, bit-exact with TFLM's MultiplyByQuantizedMultiplier. `first_channel` indexes params
void Requantize(int rows, int cols, const ChannelParams &params, int first_channel,
                const OutputStage &stage, int8_t *out, int out_stride);

}  // namespace coralnpu_v2::opt::vme

#endif  // SW_OPT_VME_GEMM_H_
