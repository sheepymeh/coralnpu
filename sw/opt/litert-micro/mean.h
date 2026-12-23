#ifndef SW_OPT_LITERT_MICRO_MEAN_H_
#define SW_OPT_LITERT_MICRO_MEAN_H_

#include "tensorflow/lite/micro/micro_common.h"

namespace coralnpu_v2::opt::litert_micro {

// MEAN over height and width of 4D int8 tensors on RVV, bit-exact with TFLM reference kernel
// Other types and axes use reference kernel
// MicroMutableOpResolver::AddMean takes no registration, overwrite the one it added, see FindOp
// Keep its builtin_code, TFLM selects the parser with it
TFLMRegistration Register_MEAN();

}  // namespace coralnpu_v2::opt::litert_micro

#endif  // SW_OPT_LITERT_MICRO_MEAN_H_
