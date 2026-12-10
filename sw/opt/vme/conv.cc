#include "sw/opt/vme/conv.h"

#include <riscv_vector.h>

#include <algorithm>

#include "sw/opt/litert-micro/depthwise_conv.h"
#include "sw/opt/litert-micro/memory_util.h"
#include "sw/opt/rvv_opt.h"
#include "sw/opt/vme/gemm.h"
#include "sw/opt/vme/kernel_util.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace coralnpu_v2::opt::vme {
namespace {

// Output pixels as GEMM rows. Filter windows are read from a zero-point padded copy of the input
// when they reach outside the image or Im2col would read past it, so no read checks bounds
struct Geometry {
  int in_h, in_w, in_c;
  int out_h, out_w;
  int filter_h, filter_w;
  int stride_h, stride_w;
  int dilation_h, dilation_w;
  int pad_h, pad_w;        // top and left
  int padded_h, padded_w;  // in_h and in_w unless padded
  bool padded;
  bool direct;     // filter rows are whole kDepthAlign steps, GemmBlock can read windows in place
  int lhs_stride;  // Im2col rows, with room for the last gather spilling past depth. 0 if unused

  int Depth() const { return filter_h * filter_w * in_c; }
  // Contiguous input bytes per filter row, all of it or, with dilation, one pixel
  int Run() const { return dilation_w == 1 ? filter_w * in_c : in_c; }
  size_t PaddedBytes() const {
    return padded ? static_cast<size_t>(padded_h) * padded_w * in_c + kDepthAlign : 0;
  }
  // Offset of output pixel p's window in the (padded) input
  int Window(int p) const {
    return (p / out_w * stride_h * padded_w + p % out_w * stride_w) * in_c;
  }
  // Whether output pixels [p, p + 16) are in one output row
  bool InRow(int p) const { return p % out_w + 16 <= out_w; }
};

// A convolution on the VME, conv.weights.rhs.rows is null when it does not apply
struct Conv {
  Weights weights;
  Geometry geometry;
  int scratch_index;  // kBlockRows lhs rows, then the padded input
};

struct OpData {
  // First member, tflite::ConvPrepare and the reference kernel cast user_data to OpDataConv
  tflite::OpDataConv reference;
  Conv conv;
};

struct DepthwiseOpData {
  // First member, sw/opt's depthwise kernel casts user_data to it, TFLM to its OpDataConv base
  litert_micro::OpDataConvCustom fallback;
  Conv conv;
};

// Params is TfLiteConvParams or TfLiteDepthwiseConvParams, filters are [*][filter_h][filter_w][*]
template <typename Params>
Geometry MakeGeometry(const TfLiteIntArray *input, const TfLiteIntArray *filter,
                      const TfLiteIntArray *output, const Params &params,
                      const TfLitePaddingValues &padding) {
  Geometry g = {
      input->data[1],
      input->data[2],
      input->data[3],
      output->data[1],
      output->data[2],
      filter->data[1],
      filter->data[2],
      params.stride_height,
      params.stride_width,
      params.dilation_height_factor,
      params.dilation_width_factor,
      padding.height,
      padding.width,
  };
  if (g.filter_h == 1 && g.filter_w == 1 && g.stride_h == 1 && g.stride_w == 1) {
    // Pixels map one to one, as a single row
    g.in_w *= g.in_h;
    g.out_w *= g.out_h;
    g.in_h = g.out_h = 1;
  }
  g.padded_h =
      std::max(g.in_h + g.pad_h, (g.out_h - 1) * g.stride_h + (g.filter_h - 1) * g.dilation_h + 1);
  g.padded_w =
      std::max(g.in_w + g.pad_w, (g.out_w - 1) * g.stride_w + (g.filter_w - 1) * g.dilation_w + 1);
  const int spill = PaddedDepth(g.Run()) - g.Run();
  g.padded        = g.padded_h != g.in_h || g.padded_w != g.in_w || spill != 0;
  g.direct        = g.in_c % kDepthAlign == 0 && g.dilation_w == 1;
  g.lhs_stride    = g.direct && g.out_w % 16 == 0 ? 0 : PaddedDepth(g.Depth() + spill);
  return g;
}

// Zero-point padded copy of one image, followed by kDepthAlign bytes Im2col may read
void Pad(const Geometry &g, const int8_t *image, int8_t zero_point, int8_t *padded) {
  Memset(padded, zero_point, g.PaddedBytes());
  for (int y = 0; y < g.in_h; ++y) {
    Memcpy(padded + ((y + g.pad_h) * g.padded_w + g.pad_w) * g.in_c, image + y * g.in_w * g.in_c,
           g.in_w * g.in_c);
  }
}

// lhs rows for output pixels [first, first + rows) of one image, gathered from `source` (the
// padded copy or the image). Each strided segment load and store moves 8 bytes of up to 16 pixels
// of one output row, so a run that is not a multiple of 8 spills into bytes written later or past
// depth, where the weights are zero
void Im2col(const Geometry &g, const int8_t *source, int first, int rows, int8_t *lhs) {
  const int run          = g.Run();
  const int runs_per_row = g.filter_w * g.in_c / run;
  const int src_stride   = g.stride_w * g.in_c;
  for (int r = 0; r < rows;) {
    const size_t n   = std::min({rows - r, g.out_w - (first + r) % g.out_w, 16});
    const int8_t *in = source + g.Window(first + r);
    int8_t *dst      = lhs + r * g.lhs_stride;
    for (int ky = 0; ky < g.filter_h; ++ky) {
      for (int i = 0; i < runs_per_row; ++i, dst += run) {
        const int8_t *src = in + (ky * g.dilation_h * g.padded_w + i * g.dilation_w) * g.in_c;
        for (int k = 0; k < run; k += kDepthAlign) {
          __riscv_vssseg8e8_v_i8m1x8(dst + k, g.lhs_stride,
                                     __riscv_vlsseg8e8_v_i8m1x8(src + k, src_stride, n), n);
        }
      }
    }
    r += n;
  }
}

// weights[channels][filter_h * filter_w * in_c] must outlive the op
template <typename Params>
TfLiteStatus PrepareConv(TfLiteContext *context, const TfLiteTensor *input,
                         const TfLiteTensor *filter, const TfLiteTensor *output,
                         const Params &params, const tflite::OpDataConv &reference,
                         const int8_t *weights, const TfLiteTensor *bias, Conv *conv) {
  const Geometry g =
      MakeGeometry(input->dims, filter->dims, output->dims, params, reference.padding);
  TF_LITE_ENSURE_STATUS(PrepareWeights(
      context, weights, bias != nullptr ? bias->data.i32 : nullptr, output->dims->data[3],
      g.Depth(), reference.input_zero_point, reference.per_channel_output_multiplier,
      reference.per_channel_output_shift, /*per_channel=*/true, &conv->weights));
  conv->geometry = g;
  return context->RequestScratchBufferInArena(context, kBlockRows * g.lhs_stride + g.PaddedBytes(),
                                              &conv->scratch_index);
}

// Input and output are tensors 0 of both CONV_2D and DEPTHWISE_CONV_2D
void EvalConv(TfLiteContext *context, TfLiteNode *node, const Conv &conv,
              const tflite::OpDataConv &reference) {
  const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor *output      = tflite::micro::GetEvalOutput(context, node, 0);
  const Geometry &g             = conv.geometry;
  const int batches             = input->dims->data[0];
  const int pixels              = g.out_h * g.out_w;
  const int channels            = output->dims->data[3];
  const int depth_steps         = PaddedDepth(g.Depth()) / kDepthAlign;

  auto *lhs_buffer = static_cast<int8_t *>(context->GetScratchBuffer(context, conv.scratch_index));
  int8_t *padded   = lhs_buffer + kBlockRows * g.lhs_stride;
  const OutputStage stage = {reference.output_zero_point, reference.output_activation_min,
                             reference.output_activation_max};

  for (int b = 0; b < batches; ++b) {
    const int8_t *image =
        tflite::micro::GetTensorData<int8_t>(input) + b * g.in_h * g.in_w * g.in_c;
    int8_t *out          = tflite::micro::GetTensorData<int8_t>(output) + b * pixels * channels;
    const int8_t *source = image;
    if (g.padded) {
      Pad(g, image, reference.input_zero_point, padded);
      source = padded;
    }
    for (int m0 = 0; m0 < pixels; m0 += kBlockRows) {
      const int rows = std::min(kBlockRows, pixels - m0);
      Lhs lhs;
      // Groups of 16 pixels in one output row read their windows in place, one run per filter row
      if (g.direct && rows % 16 == 0 && g.InRow(m0) && (rows == 16 || g.InRow(m0 + 16))) {
        lhs = {source + g.Window(m0),
               rows > 16 ? source + g.Window(m0 + 16) : nullptr,
               g.stride_w * g.in_c,
               g.filter_w * g.in_c / kDepthAlign,
               g.filter_h,
               g.dilation_h * g.padded_w * g.in_c};
      } else {
        Im2col(g, source, m0, rows, lhs_buffer);
        lhs = {lhs_buffer, rows > 16 ? lhs_buffer + 16 * g.lhs_stride : nullptr, g.lhs_stride,
               depth_steps};
      }
      GemmRows(lhs, rows, conv.weights, channels, stage, out + m0 * channels);
    }
  }
}

void *Init(TfLiteContext *context, const char *, size_t) {
  return AllocateOpData(context, sizeof(OpData));
}

TfLiteStatus Prepare(TfLiteContext *context, TfLiteNode *node) {
  TF_LITE_ENSURE_OK(context, tflite::ConvPrepare(context, node));
  auto *data                          = static_cast<OpData *>(node->user_data);
  tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
  TfLiteTensor *input  = micro_context->AllocateTempInputTensor(node, tflite::kConvInputTensor);
  TfLiteTensor *filter = micro_context->AllocateTempInputTensor(node, tflite::kConvWeightsTensor);
  TfLiteTensor *bias   = micro_context->AllocateTempInputTensor(node, tflite::kConvBiasTensor);
  TfLiteTensor *output = micro_context->AllocateTempOutputTensor(node, tflite::kConvOutputTensor);

  // Grouped convolutions use the reference kernel
  if (input->type == kTfLiteInt8 && filter->dims->data[3] == input->dims->data[3] &&
      HasConstantWeights(context, node, filter, tflite::kConvWeightsTensor, bias,
                         tflite::kConvBiasTensor)) {
    TF_LITE_ENSURE_STATUS(PrepareConv(context, input, filter, output,
                                      *static_cast<const TfLiteConvParams *>(node->builtin_data),
                                      data->reference, filter->data.int8, bias, &data->conv));
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(bias);
  }
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext *context, TfLiteNode *node) {
  const auto &data = *static_cast<const OpData *>(node->user_data);
  if (data.conv.weights.rhs.rows == nullptr) {
    return tflite::Register_CONV_2D().invoke(context, node);
  }
  EvalConv(context, node, data.conv, data.reference);
  return kTfLiteOk;
}

void *DepthwiseInit(TfLiteContext *context, const char *, size_t) {
  return AllocateOpData(context, sizeof(DepthwiseOpData));
}

TfLiteStatus DepthwisePrepare(TfLiteContext *context, TfLiteNode *node) {
  auto *data                          = static_cast<DepthwiseOpData *>(node->user_data);
  tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
  TfLiteTensor *input =
      micro_context->AllocateTempInputTensor(node, tflite::kDepthwiseConvInputTensor);
  TfLiteTensor *filter =
      micro_context->AllocateTempInputTensor(node, tflite::kDepthwiseConvWeightsTensor);
  TfLiteTensor *bias =
      micro_context->AllocateTempInputTensor(node, tflite::kDepthwiseConvBiasTensor);
  TfLiteTensor *output =
      micro_context->AllocateTempOutputTensor(node, tflite::kDepthwiseConvOutputTensor);
  TF_LITE_ENSURE(context, input != nullptr && filter != nullptr && output != nullptr);

  // With one input channel, filter[1][h][w][channels] is CONV_2D's [channels][h][w][1] transposed
  const bool vme = input->type == kTfLiteInt8 && input->dims->data[3] == 1 &&
                   HasConstantWeights(context, node, filter, tflite::kDepthwiseConvWeightsTensor,
                                      bias, tflite::kDepthwiseConvBiasTensor);
  TfLiteStatus status = kTfLiteOk;
  if (vme) {
    const int channels = filter->dims->data[3];
    const int depth    = filter->dims->data[1] * filter->dims->data[2];
    auto *weights =
        static_cast<int8_t *>(context->AllocatePersistentBuffer(context, channels * depth));
    status = weights != nullptr ? tflite::DepthwiseConvPrepare(context, node) : kTfLiteError;
    if (status == kTfLiteOk) {
      for (int c = 0; c < channels; ++c) {
        for (int k = 0; k < depth; ++k) {
          weights[c * depth + k] = filter->data.int8[k * channels + c];
        }
      }
      status = PrepareConv(context, input, filter, output,
                           *static_cast<const TfLiteDepthwiseConvParams *>(node->builtin_data),
                           data->fallback, weights, bias, &data->conv);
    }
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(bias);
  }
  micro_context->DeallocateTempTfLiteTensor(output);
  TF_LITE_ENSURE_STATUS(status);
  return vme ? kTfLiteOk : litert_micro::Register_DEPTHWISE_CONV_2D().prepare(context, node);
}

TfLiteStatus DepthwiseEval(TfLiteContext *context, TfLiteNode *node) {
  const auto &data = *static_cast<const DepthwiseOpData *>(node->user_data);
  if (data.conv.weights.rhs.rows == nullptr) {
    return litert_micro::Register_DEPTHWISE_CONV_2D().invoke(context, node);
  }
  EvalConv(context, node, data.conv, data.fallback);
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_CONV_2D() {
  TFLMRegistration registration = tflite::Register_CONV_2D();
  registration.init             = Init;
  registration.prepare          = Prepare;
  registration.invoke           = Eval;
  return registration;
}

TFLMRegistration Register_DEPTHWISE_CONV_2D() {
  TFLMRegistration registration = litert_micro::Register_DEPTHWISE_CONV_2D();
  registration.init             = DepthwiseInit;
  registration.prepare          = DepthwisePrepare;
  registration.invoke           = DepthwiseEval;
  return registration;
}

}  // namespace coralnpu_v2::opt::vme
