#ifndef SW_OPT_LITERT_MICRO_PAD_H_
#define SW_OPT_LITERT_MICRO_PAD_H_

#include "tensorflow/lite/micro/micro_common.h"

namespace coralnpu_v2::opt::litert_micro {

// PAD of height and width of 4D int8 tensors with RVV row copies
// Other types and paddings use reference kernel
TFLMRegistration Register_PAD();

}  // namespace coralnpu_v2::opt::litert_micro

#endif  // SW_OPT_LITERT_MICRO_PAD_H_
