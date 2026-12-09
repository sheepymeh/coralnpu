#ifndef SW_OPT_VME_FULLY_CONNECTED_H_
#define SW_OPT_VME_FULLY_CONNECTED_H_

#include "tensorflow/lite/micro/micro_common.h"

namespace coralnpu_v2::opt::vme {

// FULLY_CONNECTED with int8 input and constant symmetric int8 weights on the VME, per-tensor or
// per-channel quantized. Other types use TFLM's reference kernel. Rows are processed 32 at a time,
// so single-row inputs leave most of the matrix unit idle
TFLMRegistration Register_FULLY_CONNECTED();

}  // namespace coralnpu_v2::opt::vme

#endif  // SW_OPT_VME_FULLY_CONNECTED_H_
