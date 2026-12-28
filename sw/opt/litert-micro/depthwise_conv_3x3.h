// int8 depthwise convolution with 3x3 filters, stride 1 or 2 and depth multiplier 1
#ifndef SW_OPT_LITERT_MICRO_DEPTHWISE_CONV_3X3_H_
#define SW_OPT_LITERT_MICRO_DEPTHWISE_CONV_3X3_H_

#include "sw/opt/litert-micro/memory_util.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"

namespace coralnpu_v2::opt::litert_micro {

// Copies filter and bias, Eval does not read them from the model
// Sets data->depthwise_strips to null for ops Eval does not support
TfLiteStatus PrepareDepthwise3x3(TfLiteContext *context, const TfLiteDepthwiseConvParams &params,
                                 const TfLiteTensor &input, const TfLiteTensor &filter,
                                 const TfLiteTensor *bias, const TfLiteTensor &output,
                                 OpDataConvCustom *data);

void EvalDepthwise3x3(TfLiteContext *context, const TfLiteDepthwiseConvParams &params,
                      const OpDataConvCustom &data, const TfLiteEvalTensor &input,
                      TfLiteEvalTensor *output);

}  // namespace coralnpu_v2::opt::litert_micro

#endif  // SW_OPT_LITERT_MICRO_DEPTHWISE_CONV_3X3_H_
