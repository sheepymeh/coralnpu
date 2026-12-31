#include "sw/opt/litert-micro/conv_any.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "sw/opt/litert-micro/memory_util.h"
#include "sw/opt/rvv_opt.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

#ifdef USE_TFLM_COMPRESSION
#error "USE_TFLM_COMPRESSION is not supported"
#endif  // USE_TFLM_COMPRESSION

namespace coralnpu_v2::opt::litert_micro {

struct ConvAnyData : public tflite::OpDataConv {
  TfLiteConvParams params;
  bool depthwise;        // weights are [1][filter_h][filter_w][out], not [out][...][in]
  int run;               // input bytes under a filter row, rounded up to kWord
  int strip_bytes;       // of packed weights, 0 if all output channels use DotPixels
  int heap_bytes;        // of packed weights and column offsets
  bool padded;           // whether windows need a zero-point padded copy of the input
  int rows;              // output rows computed from one band of the input
  int band_h, padded_w;  // of the padded band
  int scratch_index;     // room for heap_bytes if the heap is full, then padded band
};

namespace {

constexpr int kPixels = 4;   // output pixels computed at once
constexpr int kLanes  = 16;  // output channels computed at once
constexpr int kWord   = 4;   // input bytes loaded at once

// Whether DotPixels is faster than ConvPixels for this many output channels at once (measured)
bool UseDot(int channels, int filter_bytes) { return 64 * channels <= filter_bytes; }

// acc += input byte * weights for each pixel
// Pixels alternate, as an accumulator has to wait for its previous product
inline void MulAdd(const uint32_t (&words)[kPixels], int byte, vint16m2_t weights, vint32m4_t &acc0,
                   vint32m4_t &acc1, vint32m4_t &acc2, vint32m4_t &acc3) {
  const auto input = [&](int pixel) { return static_cast<int8_t>(words[pixel] >> 8 * byte); };
  acc0             = __riscv_vwmacc_vx_i32m4(acc0, input(0), weights, kLanes);
  acc1             = __riscv_vwmacc_vx_i32m4(acc1, input(1), weights, kLanes);
  acc2             = __riscv_vwmacc_vx_i32m4(acc2, input(2), weights, kLanes);
  acc3             = __riscv_vwmacc_vx_i32m4(acc3, input(3), weights, kLanes);
}

// Bit-exact with TFLM, shift is positive to the left
inline void Requantize(const tflite::OpDataConv &data, vint32m4_t acc, vint32m4_t multiplier,
                       vint32m4_t shift, size_t vl, int8_t *out) {
  const vint32m4_t left  = __riscv_vmax_vx_i32m4(shift, 0, vl);
  const vint32m4_t right = __riscv_vrsub_vx_i32m4(__riscv_vmin_vx_i32m4(shift, 0, vl), 0, vl);
  acc                    = __riscv_vsll_vv_i32m4(acc, __riscv_vreinterpret_v_i32m4_u32m4(left), vl);
  acc                    = __riscv_vsmul_vv_i32m4(acc, multiplier, __RISCV_VXRM_RNU, vl);
  // vnclip rounds ties up, TFLM away from zero, so -1 for negative values
  acc = __riscv_vsub_vv_i32m4_mu(__riscv_vmslt_vx_i32m4_b8(acc, 0, vl), acc, acc,
                                 __riscv_vmin_vx_i32m4(right, 1, vl), vl);
  const vuint16m2_t right16 =
      __riscv_vreinterpret_v_i16m2_u16m2(__riscv_vncvt_x_x_w_i16m2(right, vl));
  vint16m2_t out16 = __riscv_vnclip_wv_i16m2(acc, right16, __RISCV_VXRM_RNU, vl);
  out16            = __riscv_vsadd_vx_i16m2(out16, data.output_zero_point, vl);
  vint8m1_t out8   = __riscv_vnclip_wx_i8m1(out16, 0, __RISCV_VXRM_RNU, vl);
  out8             = __riscv_vmax_vx_i8m1(out8, data.output_activation_min, vl);
  out8             = __riscv_vmin_vx_i8m1(out8, data.output_activation_max, vl);
  __riscv_vse8_v_i8m1(out, out8, vl);
}

// Transposes weights of vl <= kLanes output channels to [filter_h][run][kLanes], zero-padded, so
// that one vector holds the weights an input byte is multiplied with
// Folds input zero point into bias: sum((x - zero_point) * w) = sum(x * w) - zero_point * sum(w)
void PackStrip(const ConvAnyData &data, const int *filter_dims, const int8_t *weights,
               const int32_t *bias, size_t vl, int8_t *packed, int32_t *packed_bias) {
  const int row_bytes   = filter_dims[2] * filter_dims[3];
  const int byte_stride = data.depthwise ? filter_dims[0] : 1;  // to the next filter byte
  const int lane_stride = data.depthwise ? 1 : filter_dims[1] * row_bytes;
  vint32m4_t sum        = __riscv_vmv_v_x_i32m4(0, vl);
  for (int y = 0; y < filter_dims[1];
       ++y, weights += row_bytes * byte_stride, packed += data.run * kLanes) {
    int i = 0;
    for (; !data.depthwise && i + kWord <= row_bytes; i += kWord) {
      const vint8m1x4_t w = __riscv_vlsseg4e8_v_i8m1x4(weights + i, lane_stride, vl);
      int8_t *lanes       = packed + i * kLanes;
      __riscv_vse8_v_i8m1(lanes + 0 * kLanes, __riscv_vget_v_i8m1x4_i8m1(w, 0), vl);
      __riscv_vse8_v_i8m1(lanes + 1 * kLanes, __riscv_vget_v_i8m1x4_i8m1(w, 1), vl);
      __riscv_vse8_v_i8m1(lanes + 2 * kLanes, __riscv_vget_v_i8m1x4_i8m1(w, 2), vl);
      __riscv_vse8_v_i8m1(lanes + 3 * kLanes, __riscv_vget_v_i8m1x4_i8m1(w, 3), vl);
    }
    // A whole word could reach past the end of the filter tensor
    for (; i < row_bytes; ++i) {
      __riscv_vse8_v_i8m1(packed + i * kLanes,
                          __riscv_vlse8_v_i8m1(weights + i * byte_stride, lane_stride, vl), vl);
    }
    Memset(packed + row_bytes * kLanes, 0, (data.run - row_bytes) * kLanes);
    for (int i = 0; i < row_bytes; ++i) {
      const vint8m1_t w = __riscv_vle8_v_i8m1(packed + i * kLanes, vl);
      sum               = __riscv_vwadd_wv_i32m4(sum, __riscv_vsext_vf2_i16m2(w, vl), vl);
    }
  }
  sum = __riscv_vmul_vx_i32m4(sum, -data.input_zero_point, vl);
  if (bias != nullptr) {
    sum = __riscv_vadd_vv_i32m4(sum, __riscv_vle32_v_i32m4(bias, vl), vl);
  }
  __riscv_vse32_v_i32m4(packed_bias, sum, vl);
}

// Channels [channel, channel + vl) of kPixels output pixels from their windows in the input
// Not inlined as ConvEval would take scalar registers from the inner loop
[[gnu::noinline]] void ConvPixels(const ConvAnyData &data, const int8_t *weights,
                                  const int32_t *bias, int filter_h,
                                  const int8_t *const (&windows)[kPixels], int row_stride,
                                  int channel, size_t vl, int8_t *const (&outputs)[kPixels]) {
  vint32m4_t acc0 = __riscv_vle32_v_i32m4(bias, vl);
  vint32m4_t acc1 = acc0, acc2 = acc0, acc3 = acc0;
  for (int y = 0; y < filter_h; ++y) {
    for (int i = 0; i < data.run; i += kWord, weights += kWord * kLanes) {
      uint32_t words[kPixels];
      for (int p = 0; p < kPixels; ++p) {
        words[p] = *reinterpret_cast<const uint32_t *>(windows[p] + y * row_stride + i);
      }
      const vint16m8_t w =
          __riscv_vsext_vf2_i16m8(__riscv_vle8_v_i8m4(weights, kWord * kLanes), kWord * kLanes);
      MulAdd(words, 0, __riscv_vget_v_i16m8_i16m2(w, 0), acc0, acc1, acc2, acc3);
      MulAdd(words, 1, __riscv_vget_v_i16m8_i16m2(w, 1), acc0, acc1, acc2, acc3);
      MulAdd(words, 2, __riscv_vget_v_i16m8_i16m2(w, 2), acc0, acc1, acc2, acc3);
      MulAdd(words, 3, __riscv_vget_v_i16m8_i16m2(w, 3), acc0, acc1, acc2, acc3);
    }
  }
  const vint32m4_t shift = __riscv_vle32_v_i32m4(data.per_channel_output_shift + channel, vl);
  const vint32m4_t multiplier =
      __riscv_vle32_v_i32m4(data.per_channel_output_multiplier + channel, vl);
  Requantize(data, acc0, multiplier, shift, vl, outputs[0]);
  Requantize(data, acc1, multiplier, shift, vl, outputs[1]);
  Requantize(data, acc2, multiplier, shift, vl, outputs[2]);
  Requantize(data, acc3, multiplier, shift, vl, outputs[3]);
}

// Same for `pixels` output pixels, with the weights of the filter tensor. Vectors run along filter
// rows, as few output channels would leave most lanes of ConvPixels idle
[[gnu::noinline]] void DotPixels(const ConvAnyData &data, const int *filter_dims,
                                 const int8_t *weights, const int32_t *bias,
                                 const int8_t *const (&windows)[kPixels], int row_stride,
                                 int channel, size_t vl, int pixels,
                                 int8_t *const (&outputs)[kPixels]) {
  const int row_bytes = filter_dims[2] * filter_dims[3];
  const size_t max_vl = __riscv_vsetvlmax_e32m8();
  for (int p = 0; p < pixels; ++p) {
    const int8_t *w = weights;
    int32_t acc[kLanes];
    for (size_t c = 0; c < vl; ++c) {
      vint32m8_t sums = __riscv_vmv_v_x_i32m8(0, max_vl);
      for (int y = 0; y < filter_dims[1]; ++y, w += row_bytes) {
        const int8_t *in = windows[p] + y * row_stride;
        for (size_t i = 0, n; i < static_cast<size_t>(row_bytes); i += n) {
          n = __riscv_vsetvl_e8m2(row_bytes - i);
          const vint16m4_t input =
              __riscv_vwsub_vx_i16m4(__riscv_vle8_v_i8m2(in + i, n), data.input_zero_point, n);
          const vint16m4_t weight = __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(w + i, n), n);
          sums                    = __riscv_vwmacc_vv_i32m8_tu(sums, input, weight, n);
        }
      }
      const vint32m1_t start = __riscv_vmv_s_x_i32m1(bias != nullptr ? bias[c] : 0, 1);
      acc[c] = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m8_i32m1(sums, start, max_vl));
    }
    Requantize(data, __riscv_vle32_v_i32m4(acc, vl),
               __riscv_vle32_v_i32m4(data.per_channel_output_multiplier + channel, vl),
               __riscv_vle32_v_i32m4(data.per_channel_output_shift + channel, vl), vl, outputs[p]);
  }
}

// Zero-point padded copy of input rows from `top` on, which is negative in the padding, followed by
// a word that windows may read
void Pad(const ConvAnyData &data, const int *in_dims, int dilation_w, const int *columns,
         const int8_t *in, int top, int8_t *padded) {
  const int stride = data.padded_w * in_dims[3];
  const int pixels = dilation_w == 1 ? in_dims[2] : 1;  // copied at once
  const int first  = std::max(top, 0);
  const int last   = std::min(top + data.band_h, in_dims[1]);
  Memset(padded, data.input_zero_point, data.band_h * stride + kWord);
  padded += (first - top) * stride;
  in += first * in_dims[2] * in_dims[3];
  for (int y = first; y < last; ++y, padded += stride) {
    for (int x = 0; x < in_dims[2]; x += pixels, in += pixels * in_dims[3]) {
      Memcpy(padded + columns[data.padding.width + x], in, pixels * in_dims[3]);
    }
  }
}

TfLiteStatus PrepareKernel(TfLiteContext *context, const TfLiteConvParams &params,
                           const TfLiteTensor &input, const TfLiteTensor &filter,
                           const TfLiteTensor &output, ConvAnyData *data) {
  const int *in_dims      = input.dims->data;
  const int *out_dims     = output.dims->data;
  const int filter_dims[] = {out_dims[3], filter.dims->data[1], filter.dims->data[2], in_dims[3]};
  // Input pixels under a filter
  const int window_h = (filter_dims[1] - 1) * params.dilation_height_factor + 1;
  const int window_w = (filter_dims[2] - 1) * params.dilation_width_factor + 1;
  const int run      = filter_dims[2] * filter_dims[3];
  data->run          = (run + kWord - 1) / kWord * kWord;
  // Room for padded input and last window
  const int padded_h     = std::max(in_dims[1] + data->padding.height,
                                    (out_dims[1] - 1) * params.stride_height + window_h);
  data->padded_w         = std::max(in_dims[2] + data->padding.width,
                                    (out_dims[2] - 1) * params.stride_width + window_w);
  const int widest_strip = std::min(kLanes, out_dims[3]);
  data->strip_bytes      = !data->depthwise && UseDot(widest_strip, filter_dims[1] * run)
                               ? 0
                               : filter_dims[1] * data->run * kLanes;
  // DotPixels reads no further than its filter row
  data->padded = padded_h != in_dims[1] || data->padded_w != in_dims[2] ||
                 params.dilation_width_factor != 1 || (data->run != run && data->strip_bytes != 0);
  // Strips copy all bands again, so bands are as large as fits in 4 bytes per output value
  data->heap_bytes    = data->strip_bytes + data->padded_w * sizeof(int);
  const int row_bytes = data->padded_w * in_dims[3];
  const int spare     = out_dims[1] * out_dims[2] * out_dims[3] * 4 - data->heap_bytes - kWord;
  int fitting         = (spare / row_bytes - window_h) / params.stride_height + 1;
  if (out_dims[3] <= kLanes) {
    fitting = std::min(fitting, 2 * kPixels);  // one strip, copies only rows shared by bands again
  }
  data->rows = out_dims[1];
  if (data->padded && fitting < data->rows) {
    // DotPixels needs no whole steps, but few channels are not worth copying rows more often
    const int whole = data->strip_bytes == 0 && out_dims[3] >= kLanes ? 1 : kPixels;
    data->rows      = std::min(std::max(fitting / whole, 1) * whole, data->rows);
  }
  data->band_h           = (data->rows - 1) * params.stride_height + window_h;
  const int padded_bytes = data->padded ? data->band_h * row_bytes + kWord : 0;
  return context->RequestScratchBufferInArena(context, data->heap_bytes + padded_bytes,
                                              &data->scratch_index);
}

}  // namespace

TfLiteStatus PrepareConvAny(TfLiteContext *context, TfLiteNode *node,
                            const tflite::OpDataConv &reference, const TfLiteConvParams &params,
                            bool depthwise, const ConvAnyData **data) {
  tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
  TfLiteTensor *input  = micro_context->AllocateTempInputTensor(node, tflite::kConvInputTensor);
  TfLiteTensor *filter = micro_context->AllocateTempInputTensor(node, tflite::kConvWeightsTensor);
  TfLiteTensor *output = micro_context->AllocateTempOutputTensor(node, tflite::kConvOutputTensor);
  TF_LITE_ENSURE(context, input != nullptr && filter != nullptr && output != nullptr);

  // conv.cc has kernels for 4x4 filters without dilation
  const bool is_4x4 = filter->dims->data[1] == 4 && filter->dims->data[2] == 4 &&
                      params.dilation_height_factor == 1 && params.dilation_width_factor == 1;
  const bool grouped   = filter->dims->data[3] != input->dims->data[3];
  const bool supported = input->type == kTfLiteInt8 && filter->type == kTfLiteInt8 &&
                         (depthwise || (!grouped && !is_4x4));
  TfLiteStatus status = kTfLiteOk;
  *data               = nullptr;
  if (supported) {
    auto *own =
        static_cast<ConvAnyData *>(context->AllocatePersistentBuffer(context, sizeof(ConvAnyData)));
    TF_LITE_ENSURE(context, own != nullptr);
    static_cast<tflite::OpDataConv &>(*own) = reference;
    own->params                             = params;
    own->depthwise                          = depthwise;
    status = PrepareKernel(context, params, *input, *filter, *output, own);
    *data  = own;
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  micro_context->DeallocateTempTfLiteTensor(output);
  return status;
}

TfLiteStatus EvalConvAny(TfLiteContext *context, TfLiteNode *node, const ConvAnyData &own) {
  // On the stack as op data may be in slow external memory and int8 stores force reloads of it
  const ConvAnyData data = own;
  const auto &params     = data.params;
  const TfLiteEvalTensor *input =
      tflite::micro::GetEvalInput(context, node, tflite::kConvInputTensor);
  const TfLiteEvalTensor *filter =
      tflite::micro::GetEvalInput(context, node, tflite::kConvWeightsTensor);
  const TfLiteEvalTensor *bias =
      tflite::micro::GetEvalInput(context, node, tflite::kConvBiasTensor);
  TfLiteEvalTensor *output = tflite::micro::GetEvalOutput(context, node, tflite::kConvOutputTensor);
  const int *in_dims       = input->dims->data;
  const int *out_dims      = output->dims->data;
  const int channels       = out_dims[3];
  const int filter_dims[]  = {channels, filter->dims->data[1], filter->dims->data[2], in_dims[3]};
  const int filter_bytes   = filter_dims[1] * filter_dims[2] * filter_dims[3];
  const int row_stride     = data.padded_w * in_dims[3];
  const int8_t *weights    = tflite::micro::GetTensorData<int8_t>(filter);
  const int32_t *biases    = tflite::micro::GetOptionalTensorData<int32_t>(bias);
  const int8_t *in         = tflite::micro::GetTensorData<int8_t>(input);
  int8_t *out              = tflite::micro::GetTensorData<int8_t>(output);
  auto *scratch = static_cast<int8_t *>(context->GetScratchBuffer(context, data.scratch_index));
  auto *padded  = scratch + data.heap_bytes;
  // Heap is in DTCM, while scratch may be in slow external memory
  const auto heap = make_aligned_array<int8_t>(16, data.heap_bytes);
  int8_t *strip   = heap ? heap.get() : scratch;
  int32_t strip_bias[kLanes];
  const int stride_w      = params.stride_width;
  const int dilation_w    = params.dilation_width_factor;
  const int window_stride = params.dilation_height_factor * row_stride;
  // Offsets of columns in a padded row. Those that are dilation_w apart are stored next to each
  // other, so windows are contiguous and need no dilation
  auto *columns = reinterpret_cast<int *>(strip + data.strip_bytes);
  for (int group = 0, offset = 0; group < dilation_w; ++group) {
    for (int x = group; x < data.padded_w; x += dilation_w, offset += in_dims[3]) {
      columns[x] = offset;
    }
  }
  const int *row_end = columns + out_dims[2] * stride_w;

  for (int b = 0; b < in_dims[0]; ++b) {
    for (int c = 0; c < channels; c += kLanes) {
      const size_t vl             = std::min(kLanes, channels - c);
      const int8_t *strip_weights = weights + c * (data.depthwise ? 1 : filter_bytes);
      const int32_t *channel_bias = biases != nullptr ? biases + c : nullptr;
      const bool dot              = !data.depthwise && UseDot(vl, filter_bytes);
      if (!dot) {
        PackStrip(data, filter_dims, strip_weights, channel_bias, vl, strip, strip_bias);
      }
      for (int y = 0; y < out_dims[1]; y += data.rows) {
        const int pixels = std::min(data.rows, out_dims[1] - y) * out_dims[2];
        const int top    = y * params.stride_height - data.padding.height;
        if (data.padded && (c == 0 || data.rows < out_dims[1])) {
          Pad(data, in_dims, dilation_w, columns, in, top, padded);
        }
        const int8_t *row = data.padded ? padded : in;  // windows of an output row
        int8_t *out_pixel = out + y * out_dims[2] * channels + c;
        const int *column = columns;  // left one of a window
        for (int first = 0; first < pixels; first += kPixels) {
          const int8_t *windows[kPixels];
          int8_t *outputs[kPixels];
          for (int p = 0; p < kPixels; ++p) {
            windows[p] = row + *column;
            outputs[p] = out_pixel;
            if (first + p >= pixels - 1) {
              continue;  // last pixel fills up its step
            }
            out_pixel += channels;
            column += stride_w;
            if (column == row_end) {
              column = columns;
              row += params.stride_height * row_stride;
            }
          }
          if (dot) {
            DotPixels(data, filter_dims, strip_weights, channel_bias, windows, window_stride, c, vl,
                      std::min(kPixels, pixels - first), outputs);
          } else {
            ConvPixels(data, strip, strip_bias, filter_dims[1], windows, window_stride, c, vl,
                       outputs);
          }
        }
      }
    }
    in += in_dims[1] * in_dims[2] * in_dims[3];
    out += out_dims[1] * out_dims[2] * channels;
  }
  return kTfLiteOk;
}

}  // namespace coralnpu_v2::opt::litert_micro
