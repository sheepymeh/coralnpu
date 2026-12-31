// int8 CONV_2D of any filter size for the ops conv.cc has no kernel for, outputs equal TFLM's
// Also DEPTHWISE_CONV_2D with one input channel, whose weights are transposed
#ifndef SW_OPT_LITERT_MICRO_CONV_ANY_H_
#define SW_OPT_LITERT_MICRO_CONV_ANY_H_

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/conv.h"

namespace coralnpu_v2::opt::litert_micro {

struct ConvAnyData;

// Call after TFLM's Prepare, which fills reference
// depthwise is for the caller to set if there is one input channel
// Sets *data to null for ops EvalConvAny does not run
TfLiteStatus PrepareConvAny(TfLiteContext *context, TfLiteNode *node,
                            const tflite::OpDataConv &reference, const TfLiteConvParams &params,
                            bool depthwise, const ConvAnyData **data);

TfLiteStatus EvalConvAny(TfLiteContext *context, TfLiteNode *node, const ConvAnyData &data);

}  // namespace coralnpu_v2::opt::litert_micro

#endif  // SW_OPT_LITERT_MICRO_CONV_ANY_H_
