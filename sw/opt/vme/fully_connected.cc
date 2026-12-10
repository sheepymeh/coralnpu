#include "sw/opt/vme/fully_connected.h"

#include <algorithm>

#include "sw/opt/rvv_opt.h"
#include "sw/opt/vme/gemm.h"
#include "sw/opt/vme/kernel_util.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace coralnpu_v2::opt::vme {
namespace {

struct OpData {
  // First member, the reference prepare and invoke cast user_data to OpDataFullyConnected
  tflite::OpDataFullyConnected reference;
  Weights weights;
  int scratch_index;  // kBlockRows lhs rows
};

void *Init(TfLiteContext *context, const char *, size_t) {
  return AllocateOpData(context, sizeof(OpData));
}

TfLiteStatus Prepare(TfLiteContext *context, TfLiteNode *node) {
  TF_LITE_ENSURE_OK(context, tflite::Register_FULLY_CONNECTED().prepare(context, node));
  auto *data                          = static_cast<OpData *>(node->user_data);
  tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
  TfLiteTensor *input =
      micro_context->AllocateTempInputTensor(node, tflite::kFullyConnectedInputTensor);
  TfLiteTensor *filter =
      micro_context->AllocateTempInputTensor(node, tflite::kFullyConnectedWeightsTensor);
  TfLiteTensor *bias =
      micro_context->AllocateTempInputTensor(node, tflite::kFullyConnectedBiasTensor);

  // The reference prepare checked that input and output types match
  if (input->type == kTfLiteInt8 && data->reference.filter_zero_point == 0 &&
      HasConstantWeights(context, node, filter, tflite::kFullyConnectedWeightsTensor, bias,
                         tflite::kFullyConnectedBiasTensor)) {
    const int depth        = filter->dims->data[1];
    const bool per_channel = data->reference.is_per_channel;
    const int32_t shift    = data->reference.output_shift;
    TF_LITE_ENSURE_STATUS(
        PrepareWeights(context, filter->data.int8, bias != nullptr ? bias->data.i32 : nullptr,
                       filter->dims->data[0], depth, data->reference.input_zero_point,
                       per_channel ? data->reference.per_channel_output_multiplier
                                   : &data->reference.output_multiplier,
                       per_channel ? data->reference.per_channel_output_shift : &shift, per_channel,
                       &data->weights));
    TF_LITE_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, kBlockRows * PaddedDepth(depth), &data->scratch_index));
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  if (bias != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(bias);
  }
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext *context, TfLiteNode *node) {
  const auto &data = *static_cast<const OpData *>(node->user_data);
  if (data.weights.rhs.rows == nullptr) {
    return tflite::Register_FULLY_CONNECTED().invoke(context, node);
  }
  const TfLiteEvalTensor *input =
      tflite::micro::GetEvalInput(context, node, tflite::kFullyConnectedInputTensor);
  const TfLiteEvalTensor *filter =
      tflite::micro::GetEvalInput(context, node, tflite::kFullyConnectedWeightsTensor);
  TfLiteEvalTensor *output =
      tflite::micro::GetEvalOutput(context, node, tflite::kFullyConnectedOutputTensor);
  const tflite::RuntimeShape output_shape = tflite::micro::GetTensorShape(output);
  const int last                          = output_shape.DimensionsCount() - 1;
  const int rows                          = tflite::FlatSizeSkipDim(output_shape, last);
  const int channels                      = output_shape.Dims(last);
  const int depth                         = tflite::micro::GetTensorShape(filter).Dims(1);
  const int padded_depth                  = PaddedDepth(depth);

  auto *lhs_buffer = static_cast<int8_t *>(context->GetScratchBuffer(context, data.scratch_index));
  const OutputStage stage = {data.reference.output_zero_point, data.reference.output_activation_min,
                             data.reference.output_activation_max};
  const int8_t *in        = tflite::micro::GetTensorData<int8_t>(input);
  int8_t *out             = tflite::micro::GetTensorData<int8_t>(output);

  for (int m0 = 0; m0 < rows; m0 += kBlockRows) {
    const int block_rows = std::min(kBlockRows, rows - m0);
    const int8_t *lhs    = in + m0 * depth;
    int lhs_stride       = depth;
    // GemmBlock reads 16 or 32 rows of padded depth. A single row is read 16 times with stride 0,
    // other row counts and depths are copied. Bytes past depth may hold anything as the weights
    // are zero there
    if (depth != padded_depth || (block_rows > 1 && block_rows % 16 != 0)) {
      for (int r = 0; r < block_rows; ++r) {
        Memcpy(lhs_buffer + r * padded_depth, lhs + r * depth, depth);
      }
      lhs        = lhs_buffer;
      lhs_stride = padded_depth;
    } else if (block_rows == 1) {
      lhs_stride = 0;
    }
    const Lhs block = {lhs, block_rows > 16 ? lhs + 16 * lhs_stride : nullptr, lhs_stride,
                       padded_depth / kDepthAlign};
    GemmRows(block, block_rows, data.weights, channels, stage, out + m0 * channels);
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_FULLY_CONNECTED() {
  TFLMRegistration registration = tflite::Register_FULLY_CONNECTED();
  registration.init             = Init;
  registration.prepare          = Prepare;
  registration.invoke           = Eval;
  return registration;
}

}  // namespace coralnpu_v2::opt::vme
