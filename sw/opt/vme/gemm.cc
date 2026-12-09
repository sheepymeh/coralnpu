#include "sw/opt/vme/gemm.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstring>

#include "sw/opt/vme/zvt.h"

namespace coralnpu_v2::opt::vme {

namespace {

// Rows [first, last) of weights into blocks of kBlockCols rows, padded with zero rows and depth
void CopyRows(const int8_t *weights, int first, int last, int depth, int padded_depth,
              int8_t *dst) {
  for (int n = first; n < first + PaddedCols(last - first); ++n, dst += padded_depth) {
    memset(dst, 0, padded_depth);
    if (n < last) {
      memcpy(dst, weights + n * depth, depth);
    }
  }
}

// Row `row` of int32 tiles tile_lo and tile_hi as vectors (vtmv.v.t into v8 and v12). Reads need
// the int32 tile view, set up in the same asm so no compiler vsetvli lands in between
inline void ReadRows(uint32_t tile_lo, uint32_t tile_hi, uint32_t row, vint32m4_t &lo,
                     vint32m4_t &hi) {
  register vint32m4_t v8 asm("v8");
  register vint32m4_t v12 asm("v12");
  asm volatile(
      ".insn r 0x57, 7, 0x42, x0, %[mtype], %[vtype]\n"
      ".insn r 0x57, 7, 0x44, x0, %[tn], x0\n"
      ".insn r 0x57, 6, 0x21, x8, %[lo], x31\n"
      ".insn r 0x57, 6, 0x21, x12, %[hi], x31\n"
      : "=vr"(v8), "=vr"(v12)
      : [mtype] "r"(zvt::kMtypeInt32), [vtype] "r"(zvt::kVtypeE32M4), [tn] "r"(16),
        [lo] "r"(zvt::RowSelector(tile_lo, row)), [hi] "r"(zvt::RowSelector(tile_hi, row))
      : "vl", "vtype");
  lo = v8;
  hi = v12;
}

}  // namespace

size_t RhsCopyBytes(int cols, int depth) {
  const int copied = depth == PaddedDepth(depth) ? cols % kBlockCols : cols;
  return static_cast<size_t>(PaddedCols(copied)) * PaddedDepth(depth);
}

Rhs PrepareRhs(const int8_t *weights, int cols, int depth, int8_t *copy) {
  const int padded_depth = PaddedDepth(depth);
  const int full_cols    = cols / kBlockCols * kBlockCols;
  if (depth == padded_depth) {
    CopyRows(weights, full_cols, cols, depth, depth, copy);
    return {weights, copy, depth, full_cols};
  }
  CopyRows(weights, 0, cols, depth, padded_depth, copy);
  return {copy, copy + full_cols * padded_depth, padded_depth, full_cols};
}

void GemmBlock(const Lhs &lhs, const int8_t *rhs, int rhs_stride, int cols) {
  using zvt::Vtmms;
  zvt::Configure(zvt::kMtypeInt8, zvt::kVtypeE8Altfmt);
  // Strided segment loads put byte k of each 8-byte row segment in register v + k, so operand
  // group v holds even k and v + 1 odd k. lhs rows 0-15 go to v8-v15, rows 16-31 to v0-v7, rhs
  // rows 0-15 to v16-v23 and rows 16-31 to v24-v31. Matmuls cycle through the four tiles so
  // consecutive ones never accumulate into the same tile. Halves without rows or columns are not
  // loaded, the matmuls on their stale registers only fill tiles Requantize does not store
  const int8_t *lo     = lhs.lo;
  const int8_t *hi     = lhs.hi != nullptr ? lhs.hi : lhs.lo;
  const int8_t *rhs_hi = rhs + 16 * rhs_stride;
  const int run_skip   = lhs.pitch - lhs.run_steps * kDepthAlign;
  int runs             = lhs.runs;
  int steps;
  asm volatile(
      ".word %[z0]\n .word %[z1]\n .word %[z2]\n .word %[z3]\n"
      "1:\n"
      "mv %[n], %[run_steps]\n"
      "2:\n"
      "vlsseg8e8.v v8, (%[a0]), %[as]\n"
      "vlsseg8e8.v v16, (%[b0]), %[bs]\n"
      "beqz %[load_a1], 3f\n"
      "vlsseg8e8.v v0, (%[a1]), %[as]\n"
      "3:\n"
      "beqz %[load_b1], 4f\n"
      "vlsseg8e8.v v24, (%[b1]), %[bs]\n"
      "4:\n"
      ".word %[m0]\n .word %[m1]\n .word %[m2]\n .word %[m3]\n"
      ".word %[m4]\n .word %[m5]\n .word %[m6]\n .word %[m7]\n"
      "addi %[a0], %[a0], 8\n"
      "addi %[a1], %[a1], 8\n"
      "addi %[b0], %[b0], 8\n"
      "addi %[b1], %[b1], 8\n"
      "addi %[n], %[n], -1\n"
      "bnez %[n], 2b\n"
      "add %[a0], %[a0], %[skip]\n"
      "add %[a1], %[a1], %[skip]\n"
      "addi %[runs], %[runs], -1\n"
      "bnez %[runs], 1b\n"
      : [a0] "+r"(lo), [a1] "+r"(hi), [b0] "+r"(rhs), [b1] "+r"(rhs_hi), [runs] "+r"(runs),
        [n] "=&r"(steps)
      : [as] "r"(lhs.stride), [bs] "r"(rhs_stride), [run_steps] "r"(lhs.run_steps),
        [skip] "r"(run_skip), [load_a1] "r"(lhs.hi != nullptr), [load_b1] "r"(cols > 16),
        [z0] "i"(zvt::Vtzero(zvt::Tile(0, 0))), [z1] "i"(zvt::Vtzero(zvt::Tile(0, 1))),
        [z2] "i"(zvt::Vtzero(zvt::Tile(1, 0))), [z3] "i"(zvt::Vtzero(zvt::Tile(1, 1))),
        [m0] "i"(Vtmms(zvt::Tile(0, 0), 8, 16)), [m1] "i"(Vtmms(zvt::Tile(0, 1), 8, 24)),
        [m2] "i"(Vtmms(zvt::Tile(1, 0), 0, 16)), [m3] "i"(Vtmms(zvt::Tile(1, 1), 0, 24)),
        [m4] "i"(Vtmms(zvt::Tile(0, 0), 9, 17)), [m5] "i"(Vtmms(zvt::Tile(0, 1), 9, 25)),
        [m6] "i"(Vtmms(zvt::Tile(1, 0), 1, 17)), [m7] "i"(Vtmms(zvt::Tile(1, 1), 1, 25))
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
        "v27", "v28", "v29", "v30", "v31", "memory");
}

void FoldBias(const int8_t *weights, int channels, int depth, const int32_t *bias,
              int32_t input_offset, int32_t *folded) {
  for (int c = 0; c < channels; ++c) {
    int32_t sum = 0;
    for (int k = 0; k < depth; ++k) {
      sum += weights[c * depth + k];
    }
    folded[c] = (bias != nullptr ? bias[c] : 0) + input_offset * sum;
  }
}

void Requantize(int rows, int cols, const ChannelParams &params, int first_channel,
                const OutputStage &stage, int8_t *out, int out_stride) {
  // Applied after vnclip narrows to int16 with saturation, which keeps the clamp exact
  const int16_t offset         = stage.offset;
  const int16_t activation_min = stage.activation_min;
  const int16_t activation_max = stage.activation_max;
  for (int c0 = 0; c0 < cols; c0 += 16) {
    const int c                 = first_channel + c0;
    const size_t vl             = __riscv_vsetvl_e32m4(cols - c0);
    const vint32m4_t bias       = __riscv_vle32_v_i32m4(params.bias + c, vl);
    const vint32m4_t multiplier = __riscv_vle32_v_i32m4(params.multiplier + c, vl);
    const vint32m4_t shift      = __riscv_vle32_v_i32m4(params.shift + c, vl);
    const vuint32m4_t left =
        __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vmax_vx_i32m4(shift, 0, vl));
    const vuint16m2_t right = __riscv_vreinterpret_v_i16m2_u16m2(__riscv_vncvt_x_x_w_i16m2(
        __riscv_vmax_vx_i32m4(__riscv_vneg_v_i32m4(shift, vl), 0, vl), vl));
    // -1 where shifting right
    const vint32m4_t round_down = __riscv_vsra_vx_i32m4(shift, 31, vl);
    // Models shift every channel right, which needs neither the left shift nor round_down
    const int32_t max_shift = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredmax_vs_i32m4_i32m1(shift, __riscv_vmv_s_x_i32m1(INT32_MIN, 1), vl));
    const uint32_t tile_lo = zvt::Tile(0, c0 / 16);
    const uint32_t tile_hi = zvt::Tile(1, c0 / 16);
    // Rows r and r + 16 interleaved, two independent chains keep the vector pipeline busy
    for (int r = 0; r < std::min(rows, 16); ++r) {
      vint32m4_t lo, hi;
      ReadRows(tile_lo, tile_hi, r, lo, hi);
      lo = __riscv_vadd_vv_i32m4(lo, bias, vl);
      hi = __riscv_vadd_vv_i32m4(hi, bias, vl);
      if (max_shift > 0) {
        lo = __riscv_vsll_vv_i32m4(lo, left, vl);
        hi = __riscv_vsll_vv_i32m4(hi, left, vl);
      }
      // vsmul with round-to-nearest-up matches gemmlowp's SaturatingRoundingDoublingHighMul.
      // vnclip rounds ties up, TFLM's RoundingDivideByPOT rounds them away from zero, so subtract
      // 1 from negative values first, which cannot overflow as vsmul never returns INT32_MIN for
      // a non-negative multiplier
      lo                 = __riscv_vsmul_vv_i32m4(lo, multiplier, __RISCV_VXRM_RNU, vl);
      hi                 = __riscv_vsmul_vv_i32m4(hi, multiplier, __RISCV_VXRM_RNU, vl);
      vint32m4_t lo_sign = __riscv_vsra_vx_i32m4(lo, 31, vl);
      vint32m4_t hi_sign = __riscv_vsra_vx_i32m4(hi, 31, vl);
      if (max_shift >= 0) {
        lo_sign = __riscv_vand_vv_i32m4(lo_sign, round_down, vl);
        hi_sign = __riscv_vand_vv_i32m4(hi_sign, round_down, vl);
      }
      lo              = __riscv_vadd_vv_i32m4(lo, lo_sign, vl);
      hi              = __riscv_vadd_vv_i32m4(hi, hi_sign, vl);
      vint16m2_t lo16 = __riscv_vnclip_wv_i16m2(lo, right, __RISCV_VXRM_RNU, vl);
      vint16m2_t hi16 = __riscv_vnclip_wv_i16m2(hi, right, __RISCV_VXRM_RNU, vl);
      lo16            = __riscv_vsadd_vx_i16m2(lo16, offset, vl);
      hi16            = __riscv_vsadd_vx_i16m2(hi16, offset, vl);
      lo16            = __riscv_vmax_vx_i16m2(lo16, activation_min, vl);
      hi16            = __riscv_vmax_vx_i16m2(hi16, activation_min, vl);
      lo16            = __riscv_vmin_vx_i16m2(lo16, activation_max, vl);
      hi16            = __riscv_vmin_vx_i16m2(hi16, activation_max, vl);
      // Storing nothing past rows rather than branching keeps both chains interleaved
      __riscv_vse8_v_i8m1(out + r * out_stride + c0, __riscv_vncvt_x_x_w_i8m1(lo16, vl), vl);
      __riscv_vse8_v_i8m1(out + (r + 16) * out_stride + c0, __riscv_vncvt_x_x_w_i8m1(hi16, vl),
                          r + 16 < rows ? vl : 0);
    }
  }
}

}  // namespace coralnpu_v2::opt::vme
