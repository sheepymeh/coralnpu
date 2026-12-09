// TFLM glue shared by the VME kernels
#ifndef SW_OPT_VME_KERNEL_UTIL_H_
#define SW_OPT_VME_KERNEL_UTIL_H_

#include "sw/opt/vme/gemm.h"
#include "tensorflow/lite/c/common.h"

namespace coralnpu_v2::opt::vme {

// Constant weights[channels][depth] with the requantization of their output channels
struct Weights {
  Rhs rhs;  // rhs.rows is null when the VME path does not apply
  ChannelParams channels;
};

// Zeroed persistent op data, for TFLMRegistration::init
void *AllocateOpData(TfLiteContext *context, size_t bytes);

// Whether int8 filter and bias (may be null) are constant and uncompressed, so Prepare can read
// them
bool HasConstantWeights(TfLiteContext *context, TfLiteNode *node, const TfLiteTensor *filter,
                        int filter_index, const TfLiteTensor *bias, int bias_index);

// multiplier and shift hold one entry per channel, or one in total if !per_channel
TfLiteStatus PrepareWeights(TfLiteContext *context, const TfLiteTensor *filter,
                            const TfLiteTensor *bias, int channels, int depth,
                            int32_t input_zero_point, const int32_t *multiplier,
                            const int32_t *shift, bool per_channel, Weights *weights);

// One block of rows (output pixels or rows) against all channels into out[rows][channels]
void GemmRows(const Lhs &lhs, int rows, const Weights &weights, int channels,
              const OutputStage &stage, int8_t *out);

}  // namespace coralnpu_v2::opt::vme

#endif  // SW_OPT_VME_KERNEL_UTIL_H_
