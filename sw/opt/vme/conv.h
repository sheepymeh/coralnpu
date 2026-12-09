#ifndef SW_OPT_VME_CONV_H_
#define SW_OPT_VME_CONV_H_

#include "tensorflow/lite/micro/micro_common.h"

namespace coralnpu_v2::opt::vme {

// CONV_2D with int8 input and constant int8 weights on the VME, as im2col and GEMM. Grouped
// convolutions and other types use TFLM's reference kernel
TFLMRegistration Register_CONV_2D();

}  // namespace coralnpu_v2::opt::vme

#endif  // SW_OPT_VME_CONV_H_
