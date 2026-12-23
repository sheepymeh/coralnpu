// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SW_OPT_LITERT_MICRO_ACCUMULATOR_UTIL_H_
#define SW_OPT_LITERT_MICRO_ACCUMULATOR_UTIL_H_

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "tensorflow/lite/kernels/internal/common.h"

#if TFLITE_SINGLE_ROUNDING
#error "TFLITE_SINGLE_ROUNDING is not supported"
#endif  // TFLITE_SINGLE_ROUNDING

namespace coralnpu_v2::opt::litert_micro {

// RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(x, multiplier), right_shift)
// Bit-exact, unlike PostprocessAcc
// vssra rounds ties up, gemmlowp rounds away from zero, so -1 for negative values
// No overflow: vsmul never returns INT32_MIN for a non-negative multiplier
inline vint32m8_t ScaleExact(vint32m8_t x, int32_t multiplier, int right_shift, size_t vl) {
  x = __riscv_vsmul_vx_i32m8(x, multiplier, __RISCV_VXRM_RNU, vl);
  if (right_shift > 0) {
    x = __riscv_vadd_vv_i32m8(x, __riscv_vsra_vx_i32m8(x, 31, vl), vl);
  }
  return __riscv_vssra_vx_i32m8(x, right_shift, __RISCV_VXRM_RNU, vl);
}

// int32 to int8, min and max within int8
inline void StoreClamped(vint32m8_t x, int32_t min, int32_t max, size_t vl, int8_t *out) {
  x = __riscv_vmin_vx_i32m8(__riscv_vmax_vx_i32m8(x, min, vl), max, vl);
  __riscv_vse8_v_i8m2(out, __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(x, vl), vl), vl);
}

// Sums of vl <= 32 channels over pixels, which are `channels` apart
inline vint32m8_t SumPixels(const int8_t *in, int pixels, int channels, size_t vl) {
  constexpr int kMaxInt16Pixels = 256;  // more can overflow int16

  vint32m8_t sum = __riscv_vmv_v_x_i32m8(0, vl);
  while (pixels > 0) {
    const int block  = std::min(pixels, kMaxInt16Pixels);
    vint16m4_t sum16 = __riscv_vmv_v_x_i16m4(0, vl);
    for (int p = 0; p < block; ++p, in += channels) {
      sum16 = __riscv_vwadd_wv_i16m4(sum16, __riscv_vle8_v_i8m2(in, vl), vl);
    }
    sum = __riscv_vwadd_wv_i32m8(sum, sum16, vl);
    pixels -= block;
  }
  return sum;
}

inline void PrepareShiftParams(uint8_t *left, uint8_t *right, const int32_t *shift_in, int out_d) {
  int out_ch        = 0;
  size_t out_ch_rem = out_d;
  while (out_ch_rem > 0) {
    const size_t vl          = __riscv_vsetvl_e32m8(out_ch_rem);
    const vint32m8_t shift32 = __riscv_vle32_v_i32m8(&shift_in[out_ch], vl);
    const vint16m4_t shift16 = __riscv_vncvt_x_x_w_i16m4(shift32, vl);
    const vint8m2_t shift8   = __riscv_vncvt_x_x_w_i8m2(shift16, vl);
    const vint8m2_t neg      = __riscv_vneg_v_i8m2(shift8, vl);
    // Positive values shift to LEFT, negative shift to right.
    const vuint8m2_t shl = __riscv_vreinterpret_v_i8m2_u8m2(__riscv_vmax_vx_i8m2(shift8, 0, vl));
    const vuint8m2_t shr = __riscv_vreinterpret_v_i8m2_u8m2(__riscv_vmax_vx_i8m2(neg, 0, vl));
    __riscv_vse8_v_u8m2(&left[out_ch], shl, vl);
    __riscv_vse8_v_u8m2(&right[out_ch], shr, vl);
    out_ch += vl;
    out_ch_rem -= vl;
  }
}

// TODO(davidgao): use a param structure for reuse?
inline void PostprocessAcc(const int32_t *accs, const int32_t *bias_data, const uint8_t *lshift,
                           const int32_t *multiplier, const uint8_t *rshift, int32_t out_offset,
                           int8_t out_min, int8_t out_max, int8_t *out_data, int out_w, int out_d) {
  constexpr uint32_t vxrm = 0;  // round-to-nearest-up

  int out_ch        = 0;
  size_t out_ch_rem = out_d;
  while (out_ch_rem > 0) {
    const size_t vl = __riscv_vsetvl_e32m8(out_ch_rem);
    const vint32m8_t bias_val =
        bias_data ? __riscv_vle32_v_i32m8(&bias_data[out_ch], vl) : __riscv_vmv_v_x_i32m8(0, vl);
    const vint32m8_t mul_val = __riscv_vle32_v_i32m8(&multiplier[out_ch], vl);
    const vuint8m2_t lsh8    = __riscv_vle8_v_u8m2(&lshift[out_ch], vl);
    const vuint8m2_t rsh8    = __riscv_vle8_v_u8m2(&rshift[out_ch], vl);
    const vuint32m8_t lsh32  = __riscv_vzext_vf4_u32m8(lsh8, vl);
    const vuint32m8_t rsh32  = __riscv_vzext_vf4_u32m8(rsh8, vl);
    for (int out_x = 0; out_x < out_w; ++out_x) {
      vint32m8_t acc = __riscv_vle32_v_i32m8(&accs[out_x * out_d + out_ch], vl);
      // Apply bias
      acc = __riscv_vadd_vv_i32m8(acc, bias_val, vl);
      // int8 uses left shift BEFORE multiplier
      acc = __riscv_vsll_vv_i32m8(acc, lsh32, vl);
      acc = __riscv_vsmul_vv_i32m8(acc, mul_val, vxrm, vl);
      // int8 uses rounding right shift
      acc = __riscv_vssra_vv_i32m8(acc, rsh32, vxrm, vl);
      // Apply offset
      acc = __riscv_vadd_vx_i32m8(acc, out_offset, vl);
      // Narrow down, saturating
      const vint16m4_t out16 = __riscv_vnclip_wx_i16m4(acc, 0, vxrm, vl);
      vint8m2_t out8         = __riscv_vnclip_wx_i8m2(out16, 0, vxrm, vl);
      // Apply clamping
      out8 = __riscv_vmax_vx_i8m2(out8, out_min, vl);
      out8 = __riscv_vmin_vx_i8m2(out8, out_max, vl);
      // Write out
      __riscv_vse8_v_i8m2(&out_data[out_x * out_d + out_ch], out8, vl);
    }
    out_ch += vl;
    out_ch_rem -= vl;
  }
}

inline void PostprocessAcc16(const int32_t *accs, const int32_t *bias_data, const uint8_t *lshift,
                             const int32_t *multiplier, const uint8_t *rshift, int32_t out_offset,
                             int16_t out_min, int16_t out_max, int16_t *out_data, int out_w,
                             int out_d) {
  // Scalar post-processing to ensure absolute bit-exactness with TFLM.
  // The user requested correctness over performance for this stage.
  for (int out_x = 0; out_x < out_w; ++out_x) {
    for (int c = 0; c < out_d; ++c) {
      int64_t acc = (int64_t)accs[out_x * out_d + c];
      if (bias_data) {
        acc += (int64_t)bias_data[c];
      }

      int shift      = (int8_t)lshift[c] - (int8_t)rshift[c];
      int32_t result = tflite::MultiplyByQuantizedMultiplier(acc, multiplier[c], shift);

      result                      = std::max<int32_t>(result, out_min);
      result                      = std::min<int32_t>(result, out_max);
      out_data[out_x * out_d + c] = (int16_t)result;
    }
  }
}
}  // namespace coralnpu_v2::opt::litert_micro

#endif  // SW_OPT_LITERT_MICRO_ACCUMULATOR_UTIL_H_
