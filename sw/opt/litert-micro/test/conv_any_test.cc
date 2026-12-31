#include "sw/opt/litert-micro/conv.h"
#include "sw/opt/test/kernel_cases.h"
#include "sw/opt/test/kernel_runner.h"
#include "sw/opt/test/test_util.h"

namespace {

// Persistent arena the kernel may use for its op data, but not for weights
constexpr int kOpDataBytes = 192;

int TestCase(Rng &rng, const ConvCase &c) {
  // Undilated 4x4 filters run conv.cc's own kernels, which conv_kernel_test covers
  if (c.filter_h == 4 && c.filter_w == 4 && c.dilation_h == 1 && c.dilation_w == 1) {
    return 0;
  }
  // The reference runs groups. It can be as fast for a single output channel, which uses one lane
  // of 16, and for tiny images, as filters are packed first
  const bool tiny   = c.in_h * c.in_w <= 4 && c.filter_h * c.filter_w > 1;
  const bool faster = c.groups == 1 && c.out_c > 1 && !tiny;
  return TestConv(rng, c, coralnpu_v2::opt::litert_micro::Register_CONV_2D(), faster,
                  /*tolerance=*/0, kOpDataBytes);
}

}  // namespace

int main() {
  Rng rng(2);
  int failures = TestConvShapes(rng, TestCase) + TestRandomConvs(rng, 40, TestCase);
  // Packed weights move from the heap to the scratch buffer if it is full
  ExhaustHeap();
  failures += TestRandomConvs(rng, 20, TestCase);
  Log("conv_any_test: %d failing cases\n", failures);
  return failures;
}
