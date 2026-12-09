// GemmBlock and Requantize against scalar references
#include "sw/opt/vme/gemm.h"

#include <algorithm>
#include <cstdint>

#include "sw/opt/vme/test/test_util.h"
#include "sw/opt/vme/zvt.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace vme = coralnpu_v2::opt::vme;
namespace zvt = coralnpu_v2::opt::vme::zvt;

namespace {

constexpr int kMaxDepth = 1024;
constexpr int kMaxCols  = 96;

alignas(16) int8_t lhs[vme::kBlockRows * (kMaxDepth + 64)];
alignas(16) int8_t rhs[kMaxCols * kMaxDepth];
alignas(16) int8_t rhs_copy[vme::PaddedCols(kMaxCols) * vme::PaddedDepth(kMaxDepth)];
alignas(16) int32_t acc[vme::kBlockRows * vme::kBlockCols];

// The 32x32 block in the tiles from and to acc, one int32 tile row load (vtle32) or store
// (vtse32) per 16 values
void LoadBlock(const int32_t *acc) {
  zvt::Configure(zvt::kMtypeInt8, zvt::kVtypeE8Altfmt);
  for (int r = 0; r < vme::kBlockRows; ++r) {
    for (int g = 0; g < 2; ++g) {
      asm volatile(".insn r 0x07, 7, 0x29, x0, %0, %1"
                   :
                   : "r"(acc + r * vme::kBlockCols + 16 * g),
                     "r"(zvt::RowSelector(zvt::Tile(r / 16, g), r % 16))
                   : "memory");
    }
  }
}

void StoreBlock(int32_t *acc) {
  zvt::Configure(zvt::kMtypeInt8, zvt::kVtypeE8Altfmt);
  for (int r = 0; r < vme::kBlockRows; ++r) {
    for (int g = 0; g < 2; ++g) {
      asm volatile(".insn r 0x27, 7, 0x29, x0, %0, %1"
                   :
                   : "r"(acc + r * vme::kBlockCols + 16 * g),
                     "r"(zvt::RowSelector(zvt::Tile(r / 16, g), r % 16))
                   : "memory");
    }
  }
}

// Values from {-128, 127} with extremes, otherwise uniform
int8_t Value(Rng &rng, bool extremes) {
  return extremes ? (rng.Next() & 1 ? 127 : -128) : rng.Int8();
}

// lhs rows lhs_stride apart with depth split into `runs` runs of depth / runs bytes, 8 garbage
// bytes apart. Blocks of 16 rows leave rows 16-31 out
int TestGemm(Rng &rng, int depth, int lhs_stride, int cols, bool extremes, int rows = 32,
             int runs = 1) {
  for (int i = 0; i < vme::kBlockRows * lhs_stride; ++i) {
    lhs[i] = Value(rng, extremes);
  }
  for (int i = 0; i < cols * depth; ++i) {
    rhs[i] = Value(rng, extremes);
  }
  const int run          = depth / runs;
  const int pitch        = runs > 1 ? run + 8 : 0;
  const vme::Lhs block   = {lhs,        rows > 16 ? lhs + 16 * lhs_stride : nullptr,
                            lhs_stride, vme::PaddedDepth(run) / vme::kDepthAlign,
                            runs,       pitch};
  const vme::Rhs weights = vme::PrepareRhs(rhs, cols, depth, rhs_copy);
  int failures           = 0;
  for (int n0 = 0; n0 < cols; n0 += vme::kBlockCols) {
    vme::GemmBlock(block, weights.Block(n0), weights.stride, std::min(vme::kBlockCols, cols - n0));
    StoreBlock(acc);
    for (int r = 0; r < rows; ++r) {
      for (int n = n0; n < std::min(cols, n0 + vme::kBlockCols); ++n) {
        int32_t expected = 0;
        for (int k = 0; k < depth; ++k) {
          expected += lhs[r * lhs_stride + k / run * pitch + k % run] * rhs[n * depth + k];
        }
        const int32_t actual = acc[r * vme::kBlockCols + n - n0];
        if (actual != expected && failures++ < 4) {
          Log("gemm depth %d stride %d cols %d rows %d runs %d: [%d][%d] = %ld, expected %ld\n",
              depth, lhs_stride, cols, rows, runs, r, n, static_cast<long>(actual),
              static_cast<long>(expected));
        }
      }
    }
  }
  return failures != 0;
}

alignas(16) int32_t multipliers[vme::kBlockCols];
alignas(16) int32_t shifts[vme::kBlockCols];
alignas(16) int32_t biases[vme::kBlockCols];
alignas(16) int8_t out[vme::kBlockRows * vme::kBlockCols];

// Random multipliers and shifts, plus a multiplier of exactly 0.5 and small values to hit the
// rounding ties of both rounding steps. Output past rows and cols must stay untouched
int TestRequantize(Rng &rng, int rows, int cols) {
  for (int c = 0; c < cols; ++c) {
    switch (rng.Uniform(0, 3)) {
      case 0:
        multipliers[c] = 1 << 30;
        break;
      case 1:
        multipliers[c] = 0;
        break;
      default:
        multipliers[c] = (1 << 30) + static_cast<int32_t>(rng.Next() >> 2);
        break;
    }
    shifts[c] = rng.Uniform(-31, 7);
    biases[c] = static_cast<int32_t>(rng.Next()) >> rng.Uniform(0, 31);
  }
  const vme::ChannelParams params = {biases, multipliers, shifts};
  for (int i = 0; i < vme::kBlockRows * vme::kBlockCols; ++i) {
    acc[i] = static_cast<int32_t>(rng.Next()) >> rng.Uniform(0, 31);
  }
  const vme::OutputStage stage = {rng.Uniform(-128, 127), rng.Uniform(-128, 0),
                                  rng.Uniform(0, 127)};
  constexpr int8_t kUntouched  = 0x5a;
  std::fill_n(out, vme::kBlockRows * vme::kBlockCols, kUntouched);
  LoadBlock(acc);
  vme::Requantize(rows, cols, params, 0, stage, out, vme::kBlockCols);
  int failures = 0;
  for (int r = 0; r < vme::kBlockRows; ++r) {
    for (int c = 0; c < vme::kBlockCols; ++c) {
      int32_t expected = kUntouched;
      if (r < rows && c < cols) {
        const int32_t scaled = tflite::MultiplyByQuantizedMultiplier(
            acc[r * vme::kBlockCols + c] + biases[c], multipliers[c], shifts[c]);
        expected = std::clamp(scaled + stage.offset, stage.activation_min, stage.activation_max);
      }
      const int32_t actual = out[r * vme::kBlockCols + c];
      if (actual != expected && failures++ < 4) {
        Log("requantize acc %ld bias %ld multiplier %ld shift %ld: %ld, expected %ld\n",
            static_cast<long>(acc[r * vme::kBlockCols + c]), static_cast<long>(biases[c]),
            static_cast<long>(multipliers[c]), static_cast<long>(shifts[c]),
            static_cast<long>(actual), static_cast<long>(expected));
      }
    }
  }
  return failures != 0;
}

}  // namespace

int main() {
  Rng rng(1);
  int failures = 0;
  for (const int depth : {1, 7, 8, 9, 27, 64, 144, 1000}) {
    for (const int cols : {1, 16, 32, 33, 96}) {
      failures += TestGemm(rng, depth, vme::PaddedDepth(depth), cols, false);
    }
  }
  failures += TestGemm(rng, 576, 576 + 8, 64, false);
  failures += TestGemm(rng, 1024, 1024, 32, true);
  for (const int cols : {7, 16, 17, 48}) {
    failures += TestGemm(rng, 64, 64, cols, false, 16);
    failures += TestGemm(rng, 144, 3 * (48 + 8), cols, false, 32, 3);
    failures += TestGemm(rng, 144, 3 * (48 + 8), cols, false, 16, 3);
  }
  for (int i = 0; i < 200; ++i) {
    failures +=
        TestRequantize(rng, rng.Uniform(1, vme::kBlockRows), rng.Uniform(1, vme::kBlockCols));
  }
  Log("gemm_test: %d failing cases\n", failures);
  return failures;
}
