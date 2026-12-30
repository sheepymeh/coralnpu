#include "sw/opt/transformer/project.h"

#include <algorithm>

#include "sw/opt/vme/gemm.h"

namespace coralnpu_v2::opt::transformer {

void Project(const int8_t *x, const float *x_scales, int rows, LinearWeights w, float *y,
             int y_stride) {
  const vme::Rhs rhs                   = vme::PackedRhs(w.values, w.cols, w.depth);
  const vme::FloatChannelParams params = {w.scales, w.bias};
  for (int m0 = 0; m0 < rows; m0 += vme::kBlockRows) {
    const int block_rows = std::min(vme::kBlockRows, rows - m0);
    // Blocks of at most 16 rows take 64 columns
    const vme::Layout layout = block_rows <= 16 ? vme::Layout::kWide : vme::Layout::kGrid;
    const vme::Lhs lhs =
        vme::ContiguousLhs(x + m0 * w.depth, block_rows, w.depth, w.depth / vme::kDepthAlign);
    float *out = y + m0 * y_stride;
    for (int n0 = 0; n0 < w.cols; n0 += vme::LayoutCols(layout)) {
      const int cols = std::min(vme::LayoutCols(layout), w.cols - n0);
      vme::GemmBlock(layout, lhs, block_rows, rhs, n0, cols);
      vme::Dequantize(layout, block_rows, cols, x_scales + m0, params, n0, out + n0, y_stride);
    }
  }
}

}  // namespace coralnpu_v2::opt::transformer
