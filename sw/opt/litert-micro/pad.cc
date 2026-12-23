#include "sw/opt/litert-micro/pad.h"

#include "sw/opt/rvv_opt.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/pad.h"

namespace coralnpu_v2::opt::litert_micro {

namespace {

void PadHeightAndWidth(const tflite::PadParams &params, const int *in_dims, const int8_t *in,
                       int8_t value, const int *out_dims, int8_t *out) {
  const int channels = in_dims[3];
  const int in_row   = in_dims[2] * channels;
  const int out_row  = out_dims[2] * channels;
  const int left     = params.left_padding[2] * channels;
  const int right    = params.right_padding[2] * channels;
  for (int b = 0; b < in_dims[0]; ++b) {
    // Padding up to next input row, right of one row and left of next are contiguous
    int gap = params.left_padding[1] * out_row + left;
    for (int y = 0; y < in_dims[1]; ++y) {
      Memset(out, value, gap);
      Memcpy(out + gap, in, in_row);
      out += gap + in_row;
      in += in_row;
      gap = right + left;
    }
    const int end = right + params.right_padding[1] * out_row;
    Memset(out, value, end);
    out += end;
  }
}

TfLiteStatus PadEval(TfLiteContext *context, TfLiteNode *node) {
  const auto &data              = *static_cast<const tflite::OpData *>(node->user_data);
  const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor *output      = tflite::micro::GetEvalOutput(context, node, 0);
  // kImageStyle is 4D without batch and channel padding
  if (input->type != kTfLiteInt8 ||
      data.params.resizing_category != tflite::ResizingCategory::kImageStyle) {
    return tflite::Register_PAD().invoke(context, node);
  }

  const int8_t value =
      node->inputs->size == 3
          ? *tflite::micro::GetTensorData<int8_t>(tflite::micro::GetEvalInput(context, node, 2))
          : data.output_zero_point;
  PadHeightAndWidth(data.params, input->dims->data, tflite::micro::GetTensorData<int8_t>(input),
                    value, output->dims->data, tflite::micro::GetTensorData<int8_t>(output));
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_PAD() {
  TFLMRegistration registration = tflite::Register_PAD();
  registration.invoke           = PadEval;
  return registration;
}

}  // namespace coralnpu_v2::opt::litert_micro
