#include "sw/opt/litert-micro/depthwise_conv.h"

#include "sw/opt/litert-micro/memory_util.h"
#include "sw/opt/test/kernel_cases.h"

namespace {

using coralnpu_v2::opt::litert_micro::OpDataConvCustom;
using coralnpu_v2::opt::litert_micro::Register_DEPTHWISE_CONV_2D;

bool used_3x3;

TfLiteStatus Invoke(TfLiteContext *context, TfLiteNode *node) {
  used_3x3 = static_cast<const OpDataConvCustom *>(node->user_data)->depthwise_strips != nullptr;
  return Register_DEPTHWISE_CONV_2D().invoke(context, node);
}

int TestCase(Rng &rng, const DepthwiseConvCase &c) {
  const bool supports_3x3 = c.filter_h == 3 && c.filter_w == 3 && c.stride_h == c.stride_w &&
                            c.stride_h <= 2 && c.dilation == 1 && c.multiplier == 1 &&
                            (c.in_c == 8 || (c.in_c >= 16 && c.in_c % 4 == 0)) &&
                            c.min_weight > -128 && !c.left_shift;
  // Negative ties round differently from TFLM, invisible if the activation clamps negative values
  const bool exact =
      c.in_c == 1 || c.activation == kTfLiteActRelu || c.activation == kTfLiteActRelu6;
  TFLMRegistration registration = Register_DEPTHWISE_CONV_2D();
  registration.invoke           = Invoke;
  const bool faster             = c.in_c >= 8 || (c.in_c == 1 && c.multiplier >= 8);
  const int failed = TestDepthwiseConv(rng, c, registration, faster, /*tolerance=*/exact ? 0 : 1);
  if (used_3x3 != supports_3x3) {
    Log("  3x3 kernel %s\n", used_3x3 ? "used for unsupported case" : "not used");
    return 1;
  }
  return failed;
}

}  // namespace

int main() {
  Rng rng(6);
  const int failures = TestDepthwiseShapes(rng, TestCase);
  Log("depthwise_conv_test: %d failing cases\n", failures);
  return failures;
}
