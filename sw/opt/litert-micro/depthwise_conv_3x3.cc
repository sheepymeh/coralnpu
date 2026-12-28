#include "sw/opt/litert-micro/depthwise_conv_3x3.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "sw/opt/rvv_opt.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace coralnpu_v2::opt::litert_micro {

// int8 values per vector register
constexpr int kLanes = 16;

// Filter and output parameters of kLanes channels, 8-channel tensors fill the lanes twice
struct alignas(16) DepthwiseStrip {
  int8_t filter[9][kLanes];
  uint16_t right_shift[kLanes];
  int32_t multiplier[kLanes];
  int32_t bias[kLanes];  // with input zero point folded in
};

namespace {

// Strips of kLanes channels are computed one block of output rows at a time
// Their input is copied to a contiguous buffer with zero-point padding
// 8-channel tensors have the left and right half of each row side by side in one strip
struct Geometry {
  int in_h, in_w, channels;
  int out_h, out_w;
  int stride;
  int pad_h, pad_w;   // top and left
  int halves;         // 2 for 8 channels
  int block_rows;     // output rows per block
  int row_pixels;     // output pixels per strip row
  int padded_pixels;  // input pixels per strip row

  int Strips() const { return (channels + kLanes - 1) / kLanes; }
  // Last strip overlaps the one before instead of being partial
  int FirstChannel(int strip) const {
    return std::max(0, std::min(strip * kLanes, channels - kLanes));
  }
  int PixelBytes() const { return kLanes / halves; }
  int PaddedRowBytes() const { return padded_pixels * kLanes; }
  // ConvRows loads two rows of the window after the last one
  int PaddedBytes() const { return (block_rows * stride + 2) * PaddedRowBytes(); }
  int StripRowBytes() const { return row_pixels * kLanes; }
  // Output buffer, wider tensors are written in place
  int HalvesBytes() const { return halves == 2 ? block_rows * StripRowBytes() : 0; }
};

Geometry MakeGeometry(const TfLiteIntArray &input, const TfLiteIntArray &output, int stride,
                      const TfLitePaddingValues &padding) {
  Geometry g = {
      input.data[1],  input.data[2], input.data[3],  output.data[1],
      output.data[2], stride,        padding.height, padding.width,
  };
  g.halves        = g.channels == 8 ? 2 : 1;
  g.block_rows    = std::min(g.out_h, 16 / stride);  // larger blocks copy fewer rows twice
  g.row_pixels    = (g.out_w + g.halves - 1) / g.halves;
  g.padded_pixels = (g.row_pixels + 1) / 2 * 2 * stride + 3 - stride;  // ConvRows computes pairs
  return g;
}

void PrepareStrip(const int8_t *filter, const int32_t *bias, const tflite::OpDataConv &data,
                  int first_channel, int channels, DepthwiseStrip *strip) {
  for (int lane = 0; lane < kLanes; ++lane) {
    const int c = first_channel + lane % channels;
    int32_t sum = 0;
    for (int tap = 0; tap < 9; ++tap) {
      strip->filter[tap][lane] = filter[tap * channels + c];
      sum += strip->filter[tap][lane];
    }
    // sum((x - zero_point) * w) = sum(x * w) - zero_point * sum(w)
    strip->bias[lane]        = (bias != nullptr ? bias[c] : 0) - data.input_zero_point * sum;
    strip->multiplier[lane]  = data.per_channel_output_multiplier[c];
    strip->right_shift[lane] = -data.per_channel_output_shift[c];
  }
}

void CopyPixels(const int8_t *in, int in_stride, int8_t *out, int out_stride, int pixel_bytes,
                int pixels) {
  for (int i = 0; i < pixels;) {
    const auto *in_words = reinterpret_cast<const int32_t *>(in);
    auto *out_words      = reinterpret_cast<int32_t *>(out);
    size_t vl;
    if (pixel_bytes == 16) {
      vl = __riscv_vsetvl_e32m2(pixels - i);
      __riscv_vssseg4e32_v_i32m2x4(out_words, out_stride,
                                   __riscv_vlsseg4e32_v_i32m2x4(in_words, in_stride, vl), vl);
    } else {
      vl = __riscv_vsetvl_e32m4(pixels - i);
      __riscv_vssseg2e32_v_i32m4x2(out_words, out_stride,
                                   __riscv_vlsseg2e32_v_i32m4x2(in_words, in_stride, vl), vl);
    }
    in += vl * in_stride;
    out += vl * out_stride;
    i += vl;
  }
}

// Copies input rows [y, y + rows) of a strip, first channel at in, between their padding
// Rows outside the image are padding only
void GatherRows(const Geometry &g, const int8_t *in, int y, int rows, int8_t zero_point,
                int8_t *padded) {
  for (int half = 0; half < g.halves; ++half) {
    // Input pixel in the half's first lane, negative with left padding
    const int origin     = half * g.row_pixels * g.stride - g.pad_w;
    const int first      = std::max(0, -origin);
    const int pixels     = std::min(g.padded_pixels, g.in_w - origin) - first;
    const int8_t *in_row = in + (y * g.in_w + origin + first) * g.channels;
    int8_t *padded_row   = padded + first * kLanes + half * g.PixelBytes();
    for (int r = 0; r < rows; ++r) {
      if (y + r >= 0 && y + r < g.in_h) {
        CopyPixels(in_row, g.channels, padded_row, kLanes, g.PixelBytes(), pixels);
      } else if (half == 0) {
        Memset(padded + r * g.PaddedRowBytes(), zero_point, g.PaddedRowBytes());
      }
      in_row += g.in_w * g.channels;
      padded_row += g.PaddedRowBytes();
    }
  }
}

// Undoes the split into halves
void ScatterHalves(const Geometry &g, const int8_t *halves, int rows, int8_t *out) {
  for (int half = 0; half < g.halves; ++half) {
    const int first  = half * g.row_pixels;
    const int pixels = std::min(g.row_pixels, g.out_w - first);
    for (int r = 0; r < rows; ++r) {
      CopyPixels(halves + r * g.StripRowBytes() + half * g.PixelBytes(), kLanes,
                 out + (r * g.out_w + first) * g.channels, g.channels, g.PixelBytes(), pixels);
    }
  }
}

// clang-format off
// Input under one filter row for two output pixels in v8-v11, with stride 2 a 5th pixel in v12
#define LOAD_ROW(row)                  \
  "vl4re8.v v8, (%[" row "])\n"        \
  ".if %[stride] == 2\n"               \
  "addi %[pixel4], %[" row "], 64\n"   \
  "vl1re8.v v12, (%[pixel4])\n"        \
  ".endif\n"

// op on input column c and its weights for output pixels 0 and 1, pixel 1 starts kStride columns in
#define BOTH_PIXELS(op, products0, products1, c, weights) \
  op " " products0 ", v%[p0c" c "], " weights "\n"        \
  op " " products1 ", v%[p1c" c "], " weights "\n"

// v0-v3 = sums0 + products0, v4-v7 += products1, back to int8 lanes
#define ADD_PRODUCTS(sums0, products0, products1) \
  "vsetvli zero, zero, e16, m2, ta, ma\n"         \
  "vwadd.wv v0, " sums0 ", " products0 "\n"       \
  "vwadd.wv v4, v4, " products1 "\n"              \
  "vsetvli zero, zero, e8, m1, ta, ma\n"
// clang-format on

// Output rows of one strip from its padded input, pixels are out_stride bytes apart
// Products are summed in int16 pairs before widening to int32
// Negative ties round up instead of away from zero as in TFLM, invisible if activation_min clamps
// negative values
template <int kStride>
void ConvRows(const DepthwiseStrip &strip, const Geometry &g, const tflite::OpDataConv &data,
              const int8_t *padded, int rows, int8_t *out, int out_stride, int out_row_stride) {
  // On the stack, the asm memory clobbers would otherwise reload them every step
  const int32_t offset         = data.output_zero_point;
  const int32_t activation_min = data.output_activation_min;
  const int32_t activation_max = data.output_activation_max;
  const int row_pixels         = g.row_pixels;
  const int row_bytes          = g.PaddedRowBytes();

  // All vector registers are in use, GCC spills with intrinsics as it never runs vwadd.wv in place
  register vint32m8_t sums asm("v0");  // pixels 0 and 1 in v0-v3 and v4-v7, v4-v7 start as bias
  register vint8m1x5_t row asm("v8");  // input under one filter row
  register vint8m1_t weights22 asm("v13")     = __riscv_vle8_v_i8m1(strip.filter[8], kLanes);
  register vuint16m2_t right_shift asm("v14") = __riscv_vle16_v_u16m2(strip.right_shift, kLanes);
  register vint8m8_t weights asm("v16")       = __riscv_vle8_v_i8m8(strip.filter[0], 8 * kLanes);
  register vint16m8_t products asm("v24");  // pairs in v24 and v28 for pixel 0, v26 and v30 for 1

  // xRC is the input under filter row R and column C of either pixel
  // Row 0 of the first two pixels, later ones overlap requantization in the loop
  const int8_t *in = padded;
  int8_t *pixel4;
  asm volatile(
      "csrwi vxrm, 0\n"  // round to nearest up, setting it in the loop costs 14 cycles per step
      "vsetivli zero, 16, e8, m1, ta, ma\n"               // vle32.v loads 16 lanes under it as well
      LOAD_ROW("row0")                                    // v8-v12
      BOTH_PIXELS("vwmul.vv", "v24", "v26", "0", "v16")   // x00
      BOTH_PIXELS("vwmul.vv", "v28", "v30", "2", "v18")   // x02
      BOTH_PIXELS("vwmacc.vv", "v24", "v26", "1", "v17")  // x01
      "vle32.v v4, (%[bias])\n"                           // bias in v4-v7
      LOAD_ROW("row1")                                    // v8-v12
      : "=vr"(sums), "=vr"(row), "=vr"(products), [pixel4] "=&r"(pixel4)
      : "vr"(weights), [row0] "r"(in), [row1] "r"(in + row_bytes), [bias] "r"(strip.bias),
        [stride] "i"(kStride), [p0c0] "i"(8), [p0c1] "i"(9), [p0c2] "i"(10),
        [p1c0] "i"(8 + kStride), [p1c1] "i"(9 + kStride), [p1c2] "i"(10 + kStride)
      : "vl", "vtype", "vxrm", "memory");
  for (int y = 0; y < rows; ++y) {
    const int8_t *next_row = in + kStride * row_bytes;
    int8_t *out_pixel      = out + y * out_row_stride;
    for (int x = 0; x < row_pixels; x += 2) {
      // Next two pixels, or first ones of next row
      const int8_t *next = x + 2 < row_pixels ? in + 2 * kStride * kLanes : next_row;
      // Requantization overlaps row 0 of the next step, as each alone waits on its own results
      asm volatile(
          "vsetivli zero, 16, e8, m1, ta, ma\n"
          BOTH_PIXELS("vwmacc.vv", "v28", "v30", "0", "v19")  // x10
          ADD_PRODUCTS("v4", "v24", "v26")  // to bias
          BOTH_PIXELS("vwmul.vv", "v24", "v26", "1", "v20")   // x11
          ADD_PRODUCTS("v0", "v28", "v30")
          BOTH_PIXELS("vwmacc.vv", "v24", "v26", "2", "v21")  // x12
          LOAD_ROW("row2")
          ADD_PRODUCTS("v0", "v24", "v26")
          BOTH_PIXELS("vwmul.vv", "v28", "v30", "0", "v22")   // x20
          BOTH_PIXELS("vwmul.vv", "v24", "v26", "2", "v13")   // x22
          BOTH_PIXELS("vwmacc.vv", "v28", "v30", "1", "v23")  // x21
          ADD_PRODUCTS("v0", "v28", "v30")
          "vle32.v v28, (%[multiplier])\n"  // multiplier in v28-v31
          ADD_PRODUCTS("v0", "v24", "v26")
          LOAD_ROW("next_row0")
          "vsetvli zero, zero, e32, m4, ta, ma\n"
          "vsmul.vv v0, v0, v28\n"
          "vsmul.vv v4, v4, v28\n"
          "vsetvli zero, zero, e8, m1, ta, ma\n"
          BOTH_PIXELS("vwmul.vv", "v24", "v26", "0", "v16")   // next x00
          "vsetvli zero, zero, e16, m2, ta, ma\n"
          "vnclip.wv v0, v0, v14\n"
          "vnclip.wv v4, v4, v14\n"
          "vsadd.vx v0, v0, %[offset]\n"
          "vsadd.vx v4, v4, %[offset]\n"
          "vsetvli zero, zero, e8, m1, ta, ma\n"
          BOTH_PIXELS("vwmacc.vv", "v24", "v26", "1", "v17")  // next x01
          "vnclip.wi v0, v0, 0\n"
          "vnclip.wi v1, v4, 0\n"  // frees v4-v7 for bias before the stores
          "vmax.vx v0, v0, %[min]\n"
          "vmax.vx v1, v1, %[min]\n"
          BOTH_PIXELS("vwmul.vv", "v28", "v30", "2", "v18")   // next x02
          "vle32.v v4, (%[bias])\n"
          LOAD_ROW("next_row1")
          "vmin.vx v0, v0, %[max]\n"
          "vmin.vx v1, v1, %[max]\n"
          "vse8.v v0, (%[out0])\n"
          "vsetvli zero, %[lanes1], e8, m1, ta, ma\n"
          "vse8.v v1, (%[out1])\n"
          : "+vr"(sums), "+vr"(row), "+vr"(products), [pixel4] "=&r"(pixel4)
          : "vr"(weights), "vr"(weights22), "vr"(right_shift), [row2] "r"(in + 2 * row_bytes),
            [next_row0] "r"(next), [next_row1] "r"(next + row_bytes), [bias] "r"(strip.bias),
            [multiplier] "r"(strip.multiplier), [offset] "r"(offset), [min] "r"(activation_min),
            [max] "r"(activation_max), [out0] "r"(out_pixel), [out1] "r"(out_pixel + out_stride),
            [lanes1] "r"(x + 1 < row_pixels ? kLanes : 0),  // 0 without a second pixel
            [stride] "i"(kStride), [p0c0] "i"(8), [p0c1] "i"(9), [p0c2] "i"(10),
            [p1c0] "i"(8 + kStride), [p1c1] "i"(9 + kStride), [p1c2] "i"(10 + kStride)
          : "vl", "vtype", "memory");
      in = next;
      out_pixel += 2 * out_stride;
    }
  }
}

#undef LOAD_ROW
#undef BOTH_PIXELS
#undef ADD_PRODUCTS

bool Supported(const TfLiteDepthwiseConvParams &params, const tflite::OpDataConv &data,
               const TfLiteTensor &input, const TfLiteTensor &filter, const TfLiteTensor *bias) {
  const int channels = input.dims->data[3];
  if (input.type != kTfLiteInt8 || filter.type != kTfLiteInt8 ||
      !tflite::IsConstantTensor(&filter) || (bias != nullptr && !tflite::IsConstantTensor(bias)) ||
      filter.dims->data[1] != 3 || filter.dims->data[2] != 3 || filter.dims->data[3] != channels ||
      params.dilation_height_factor != 1 || params.dilation_width_factor != 1 ||
      params.stride_height != params.stride_width || params.stride_height > 2 ||
      (channels != 8 && channels < kLanes) || channels % 4 != 0) {  // CopyPixels moves 4 bytes
    return false;
  }
  // ConvRows only shifts right, and two products with weight -128 can overflow int16
  const int32_t *shift = data.per_channel_output_shift;
  return std::all_of(shift, shift + channels, [](int32_t s) { return s <= 0; }) &&
         std::all_of(filter.data.int8, filter.data.int8 + 9 * channels,
                     [](int8_t weight) { return weight != INT8_MIN; });
}

}  // namespace

TfLiteStatus PrepareDepthwise3x3(TfLiteContext *context, const TfLiteDepthwiseConvParams &params,
                                 const TfLiteTensor &input, const TfLiteTensor &filter,
                                 const TfLiteTensor *bias, const TfLiteTensor &output,
                                 OpDataConvCustom *data) {
  data->depthwise_strips = nullptr;
  if (!Supported(params, *data, input, filter, bias)) {
    return kTfLiteOk;
  }
  const Geometry g = MakeGeometry(*input.dims, *output.dims, params.stride_height, data->padding);
  auto *strips     = static_cast<DepthwiseStrip *>(
      context->AllocatePersistentBuffer(context, g.Strips() * sizeof(DepthwiseStrip)));
  TF_LITE_ENSURE(context, strips != nullptr);
  for (int s = 0; s < g.Strips(); ++s) {
    PrepareStrip(filter.data.int8, bias != nullptr ? bias->data.i32 : nullptr, *data,
                 g.FirstChannel(s), g.channels, &strips[s]);
  }
  data->depthwise_strips = strips;
  return context->RequestScratchBufferInArena(context, g.PaddedBytes() + g.HalvesBytes(),
                                              &data->tiled_input_buffer_index);
}

void EvalDepthwise3x3(TfLiteContext *context, const TfLiteDepthwiseConvParams &params,
                      const OpDataConvCustom &data, const TfLiteEvalTensor &input,
                      TfLiteEvalTensor *output) {
  const Geometry g = MakeGeometry(*input.dims, *output->dims, params.stride_height, data.padding);
  auto *padded =
      static_cast<int8_t *>(context->GetScratchBuffer(context, data.tiled_input_buffer_index));
  int8_t *halves       = padded + g.PaddedBytes();
  const auto conv_rows = g.stride == 1 ? ConvRows<1> : ConvRows<2>;
  const int out_stride = g.out_w * g.channels;
  // Left and right padding stays, GatherRows only writes between it
  Memset(padded, data.input_zero_point, g.PaddedBytes());
  for (int b = 0; b < input.dims->data[0]; ++b) {
    const int8_t *in =
        tflite::micro::GetTensorData<int8_t>(&input) + b * g.in_h * g.in_w * g.channels;
    int8_t *out = tflite::micro::GetTensorData<int8_t>(output) + b * g.out_h * out_stride;
    for (int s = 0; s < g.Strips(); ++s) {
      // On the stack, as it is read every step and the persistent arena may be in external memory
      DepthwiseStrip strip;
      Memcpy(&strip, &data.depthwise_strips[s], sizeof(strip));
      const int channel = g.FirstChannel(s);
      for (int y = 0; y < g.out_h; y += g.block_rows) {
        const int rows = std::min(g.block_rows, g.out_h - y);
        GatherRows(g, in + channel, y * g.stride - g.pad_h, (rows - 1) * g.stride + 3,
                   data.input_zero_point, padded);
        int8_t *out_block = out + y * out_stride + channel;
        if (g.halves == 1) {
          conv_rows(strip, g, data, padded, rows, out_block, g.channels, out_stride);
        } else {
          conv_rows(strip, g, data, padded, rows, halves, kLanes, g.StripRowBytes());
          ScatterHalves(g, halves, rows, out_block);
        }
      }
    }
  }
}

}  // namespace coralnpu_v2::opt::litert_micro
