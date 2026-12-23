#include "sw/opt/litert-micro/pad.h"

#include <cstdint>

#include "sw/opt/test/kernel_runner.h"
#include "sw/opt/test/test_util.h"
#include "tensorflow/lite/micro/kernels/pad.h"
#include "tensorflow/lite/micro/test_helpers.h"

namespace {

using tflite::testing::CreateQuantizedTensor;
using tflite::testing::CreateTensor;
using tflite::testing::IntArrayFromInts;

struct Case {
  int input[4];                 // NHWC
  int32_t paddings[4][2];       // before and after each dimension
  bool constant_value = false;  // as third input, output zero point otherwise
  bool fallback       = false;  // to reference kernel
};

constexpr int kMaxSize = 64 * 1024;

alignas(16) int8_t input[kMaxSize];
alignas(16) int8_t expected[kMaxSize];
alignas(16) int8_t actual[kMaxSize];

int TestCase(Rng &rng, const Case &c) {
  int input_dims[]    = {4, c.input[0], c.input[1], c.input[2], c.input[3]};
  int paddings_dims[] = {2, 4, 2};
  int value_dims[]    = {1, 1};
  int output_dims[5]  = {4};
  int input_size      = 1;
  int output_size     = 1;
  for (int d = 0; d < 4; ++d) {
    output_dims[d + 1] = c.paddings[d][0] + c.input[d] + c.paddings[d][1];
    input_size *= c.input[d];
    output_size *= output_dims[d + 1];
  }
  if (output_size > kMaxSize) {
    Log("pad case larger than the test buffers\n");
    return 1;
  }
  for (int i = 0; i < input_size; ++i) {
    input[i] = rng.Int8();
  }
  const int zero_point   = rng.Uniform(-128, 127);
  const int8_t value     = rng.Int8();
  TfLiteTensor tensors[] = {
      CreateQuantizedTensor(input, IntArrayFromInts(input_dims), 0.5f, zero_point),
      CreateTensor(c.paddings[0], IntArrayFromInts(paddings_dims)),
      CreateQuantizedTensor(&value, IntArrayFromInts(value_dims), 0.5f, zero_point),
      CreateQuantizedTensor(expected, IntArrayFromInts(output_dims), 0.5f, zero_point),
  };
  tensors[1].allocation_type = kTfLiteMmapRo;

  Log("pad %dx%dx%dx%d by %ld,%ld %ld,%ld %ld,%ld %ld,%ld constant %d: ", c.input[0], c.input[1],
      c.input[2], c.input[3], c.paddings[0][0], c.paddings[0][1], c.paddings[1][0],
      c.paddings[1][1], c.paddings[2][0], c.paddings[2][1], c.paddings[3][0], c.paddings[3][1],
      c.constant_value);
  int inputs[]  = {c.constant_value ? 3 : 2, 0, 1, 2};
  int outputs[] = {1, 3};
  return CompareKernels(tflite::Register_PAD(), coralnpu_v2::opt::litert_micro::Register_PAD(),
                        tensors, IntArrayFromInts(inputs), IntArrayFromInts(outputs), nullptr,
                        actual, /*expect_faster=*/!c.fallback && output_size >= 64);
}

}  // namespace

int main() {
  Rng rng(6);
  const Case cases[] = {
      // MobileNet's strided depthwise layers, padded at bottom and right only
      {{1, 56, 56, 16}, {{0, 0}, {0, 1}, {0, 1}, {0, 0}}},
      {{1, 28, 28, 64}, {{0, 0}, {0, 1}, {0, 1}, {0, 0}}},
      {{1, 14, 14, 128}, {{0, 0}, {0, 1}, {0, 1}, {0, 0}}},
      // One side at a time, none, and all with different widths
      {{1, 9, 7, 3}, {{0, 0}, {2, 0}, {0, 0}, {0, 0}}},
      {{1, 9, 7, 3}, {{0, 0}, {0, 3}, {0, 0}, {0, 0}}},
      {{1, 9, 7, 3}, {{0, 0}, {0, 0}, {1, 0}, {0, 0}}},
      {{1, 9, 7, 3}, {{0, 0}, {0, 0}, {0, 2}, {0, 0}}},
      {{1, 9, 7, 3}, {{0, 0}, {0, 0}, {0, 0}, {0, 0}}},
      {{1, 9, 7, 3}, {{0, 0}, {1, 2}, {3, 4}, {0, 0}}, true},
      // Single pixel, batches, padding longer than one vector
      {{1, 1, 1, 1}, {{0, 0}, {1, 1}, {1, 1}, {0, 0}}},
      {{3, 5, 6, 10}, {{0, 0}, {1, 0}, {0, 2}, {0, 0}}, true},
      {{2, 4, 4, 40}, {{0, 0}, {5, 5}, {5, 5}, {0, 0}}},
      // Batch and channel padding fall back
      {{1, 6, 6, 8}, {{1, 0}, {1, 1}, {1, 1}, {0, 0}}, false, true},
      {{1, 6, 6, 8}, {{0, 0}, {1, 1}, {1, 1}, {0, 3}}, true, true},
  };
  int failures = 0;
  for (const Case &c : cases) {
    failures += TestCase(rng, c);
  }
  for (int i = 0; i < 20; ++i) {
    const Case c = {
        {rng.Uniform(1, 2), rng.Uniform(1, 12), rng.Uniform(1, 12), rng.Uniform(1, 40)},
        {{0, 0},
         {rng.Uniform(0, 3), rng.Uniform(0, 3)},
         {rng.Uniform(0, 3), rng.Uniform(0, 3)},
         {0, 0}},
        rng.Next() % 2 == 0,
    };
    failures += TestCase(rng, c);
  }
  Log("pad_test: %d failing cases\n", failures);
  return failures;
}
