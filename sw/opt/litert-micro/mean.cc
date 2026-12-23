#include "sw/opt/litert-micro/mean.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>

#include "sw/opt/litert-micro/accumulator_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"

namespace coralnpu_v2::opt::litert_micro {

namespace {

// Mean of in[pixels][channels] per channel
void MeanInt8(const tflite::OpDataReduce &data, int pixels, int channels, const int8_t *in,
              int8_t *out) {
  // TFLM divides multiplier by pixels, shifted left first to keep its precision
  const int normalize = std::min(31 - __builtin_clz(pixels), 31 + data.shift);
  const auto multiplier =
      static_cast<int32_t>((static_cast<int64_t>(data.multiplier) << normalize) / pixels);
  const int shift = data.shift - normalize;
  for (int c = 0; c < channels;) {
    const size_t vl = __riscv_vsetvl_e8m2(channels - c);
    vint32m8_t x    = SumPixels(in + c, pixels, channels, vl);
    x               = __riscv_vsub_vx_i32m8(x, data.input_zp * pixels, vl);
    x               = __riscv_vsll_vx_i32m8(x, std::max(shift, 0), vl);
    x               = ScaleExact(x, multiplier, std::max(-shift, 0), vl);
    StoreClamped(__riscv_vadd_vx_i32m8(x, data.output_zp, vl), INT8_MIN, INT8_MAX, vl, out + c);
    c += vl;
  }
}

TfLiteStatus MeanEval(TfLiteContext *context, TfLiteNode *node) {
  // On the stack as op data may be in slow external memory and int8 stores force reloads of it
  const tflite::OpDataReduce data = *static_cast<const tflite::OpDataReduce *>(node->user_data);
  const TfLiteEvalTensor *input   = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor *axis    = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor *output        = tflite::micro::GetEvalOutput(context, node, 0);
  const auto *axes                = tflite::micro::GetTensorData<int32_t>(axis);
  const bool height_and_width     = input->dims->size == 4 && data.num_axis == 2 &&
                                std::min(axes[0], axes[1]) == 1 && std::max(axes[0], axes[1]) == 2;
  if (input->type != kTfLiteInt8 || !height_and_width) {
    return tflite::Register_MEAN().invoke(context, node);
  }

  const int *dims    = input->dims->data;
  const int pixels   = dims[1] * dims[2];
  const int channels = dims[3];
  for (int b = 0; b < dims[0]; ++b) {
    MeanInt8(data, pixels, channels,
             tflite::micro::GetTensorData<int8_t>(input) + b * pixels * channels,
             tflite::micro::GetTensorData<int8_t>(output) + b * channels);
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_MEAN() {
  TFLMRegistration registration = tflite::Register_MEAN();
  registration.invoke           = MeanEval;
  return registration;
}

}  // namespace coralnpu_v2::opt::litert_micro
