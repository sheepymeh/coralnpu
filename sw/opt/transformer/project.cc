#include "sw/opt/transformer/project.h"

#include <riscv_vector.h>

#include <algorithm>

namespace coralnpu_v2::opt::transformer {

namespace {

constexpr int kLanes = 16;

// sum + x[0] w0 + x[1] w1 for the two low bytes of x, whose products together fit int16
inline vint32m4_t AddPair(vint32m4_t sum, uint32_t x, vint8m1_t w0, vint8m1_t w1) {
  const vint16m2_t first = __riscv_vwmul(w0, static_cast<int8_t>(x), kLanes);
  return __riscv_vwadd_wv(sum, __riscv_vwmacc(first, static_cast<int8_t>(x >> 8), w1, kLanes),
                          kLanes);
}

}  // namespace

// Adds up weight columns times x[k], a dot product per output would load x again for each of them
void Project(const int8_t *x, const float *x_scales, int rows, LinearWeights w, float *y,
             int y_stride) {
  for (int row = 0; row < rows; ++row, x += w.depth, y += y_stride) {
    const float x_scale = x_scales[row];
    for (int col = 0; col < w.cols; col += kLanes) {
      const int8_t *weights = w.values + col * w.depth;
      vint32m4_t sum        = __riscv_vmv_v_x_i32m4(0, kLanes);
      for (int k = 0; k < w.depth; k += 8, weights += 8 * kLanes) {
        const vint8m8_t eight = __riscv_vle8_v_i8m8(weights, 8 * kLanes);
        // Words, as a load of one byte takes as long as one of four
        const uint32_t x0 = *reinterpret_cast<const uint32_t *>(x + k);
        const uint32_t x4 = *reinterpret_cast<const uint32_t *>(x + k + 4);
        sum = AddPair(sum, x0, __riscv_vget_i8m1(eight, 0), __riscv_vget_i8m1(eight, 1));
        sum = AddPair(sum, x0 >> 16, __riscv_vget_i8m1(eight, 2), __riscv_vget_i8m1(eight, 3));
        sum = AddPair(sum, x4, __riscv_vget_i8m1(eight, 4), __riscv_vget_i8m1(eight, 5));
        sum = AddPair(sum, x4 >> 16, __riscv_vget_i8m1(eight, 6), __riscv_vget_i8m1(eight, 7));
      }
      const size_t vl         = std::min(kLanes, w.cols - col);
      const vfloat32m4_t bias = w.bias != nullptr ? __riscv_vle32_v_f32m4(w.bias + col, vl)
                                                  : __riscv_vfmv_v_f_f32m4(0, vl);
      const vfloat32m4_t scales =
          __riscv_vfmul(__riscv_vle32_v_f32m4(w.scales + col, vl), x_scale, vl);
      __riscv_vse32(y + col, __riscv_vfmadd(__riscv_vfcvt_f(sum, vl), scales, bias, vl), vl);
    }
  }
}

}  // namespace coralnpu_v2::opt::transformer
