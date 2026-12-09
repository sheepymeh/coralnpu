#include "sw/opt/vme/kernel_util.h"

#include <algorithm>
#include <cstring>

#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace coralnpu_v2::opt::vme {

void *AllocateOpData(TfLiteContext *context, size_t bytes) {
  void *data = context->AllocatePersistentBuffer(context, bytes);
  if (data != nullptr) {
    memset(data, 0, bytes);
  }
  return data;
}

bool HasConstantWeights([[maybe_unused]] TfLiteContext *context, [[maybe_unused]] TfLiteNode *node,
                        const TfLiteTensor *filter, [[maybe_unused]] int filter_index,
                        const TfLiteTensor *bias, [[maybe_unused]] int bias_index) {
  bool constant = filter->type == kTfLiteInt8 && tflite::IsConstantTensor(filter) &&
                  (bias == nullptr || tflite::IsConstantTensor(bias));
#ifdef USE_TFLM_COMPRESSION
  tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
  constant = constant && !micro_context->IsTensorCompressed(node, filter_index) &&
             !micro_context->IsTensorCompressed(node, bias_index);
#endif  // USE_TFLM_COMPRESSION
  return constant;
}

TfLiteStatus PrepareWeights(TfLiteContext *context, const TfLiteTensor *filter,
                            const TfLiteTensor *bias, int channels, int depth,
                            int32_t input_zero_point, const int32_t *multiplier,
                            const int32_t *shift, bool per_channel, Weights *weights) {
  const size_t copy_bytes = RhsCopyBytes(channels, depth);
  void *copy = copy_bytes > 0 ? context->AllocatePersistentBuffer(context, copy_bytes) : nullptr;
  auto *folded_bias = static_cast<int32_t *>(
      context->AllocatePersistentBuffer(context, sizeof(int32_t) * channels));
  TF_LITE_ENSURE(context, (copy_bytes == 0 || copy != nullptr) && folded_bias != nullptr);
  weights->rhs = PrepareRhs(filter->data.int8, channels, depth, static_cast<int8_t *>(copy));
  FoldBias(filter->data.int8, channels, depth, bias != nullptr ? bias->data.i32 : nullptr,
           -input_zero_point, folded_bias);
  weights->channels = {folded_bias, multiplier, shift};
  if (!per_channel) {
    auto *broadcast = static_cast<int32_t *>(
        context->AllocatePersistentBuffer(context, 2 * sizeof(int32_t) * channels));
    TF_LITE_ENSURE(context, broadcast != nullptr);
    std::fill_n(broadcast, channels, *multiplier);
    std::fill_n(broadcast + channels, channels, *shift);
    weights->channels.multiplier = broadcast;
    weights->channels.shift      = broadcast + channels;
  }
  return kTfLiteOk;
}

void GemmRows(const Lhs &lhs, int rows, const Weights &weights, int channels,
              const OutputStage &stage, int8_t *out) {
  for (int n0 = 0; n0 < channels; n0 += kBlockCols) {
    const int cols = std::min(kBlockCols, channels - n0);
    GemmBlock(lhs, weights.rhs.Block(n0), weights.rhs.stride, cols);
    Requantize(rows, cols, weights.channels, n0, stage, out + n0, channels);
  }
}

}  // namespace coralnpu_v2::opt::vme
