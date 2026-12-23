#include <cstdint>

#include "sw/opt/litert-micro/pooling.h"
#include "sw/opt/test/kernel_runner.h"
#include "sw/opt/test/test_util.h"
#include "tensorflow/lite/kernels/padding.h"
#include "tensorflow/lite/micro/test_helpers.h"

namespace {

using tflite::testing::CreateQuantizedTensor;
using tflite::testing::IntArrayFromInts;

enum class Values {
  kRandom,
  kTies,     // sums are pixels / 2 away from a multiple of an even number of pixels
  kExtreme,  // all pixels of a channel are -128 or 127
};

struct Case {
  int batches, in_h, in_w, channels;
  int filter_h, filter_w, stride;
  TfLitePadding padding;
  TfLiteFusedActivation activation;
  Values values = Values::kRandom;
  bool fallback = false;  // to reference kernel
};

constexpr int kMaxSize = 16 * 1024;

alignas(16) int8_t input[kMaxSize];
alignas(16) int8_t expected[kMaxSize];
alignas(16) int8_t actual[kMaxSize];

int TestCase(Rng &rng, const Case &c) {
  const int out_h = tflite::ComputeOutSize(c.padding, c.in_h, c.filter_h, c.stride);
  const int out_w = tflite::ComputeOutSize(c.padding, c.in_w, c.filter_w, c.stride);
  const int size  = c.batches * c.in_h * c.in_w * c.channels;
  if (size > kMaxSize) {
    Log("average pool case larger than the test buffers\n");
    return 1;
  }
  for (int i = 0; i < size; ++i) {
    // Same for all pixels of a channel, of both signs
    const int base = (i % c.channels * 37) % 255 - 128;
    switch (c.values) {
      case Values::kRandom:
        input[i] = rng.Int8();
        break;
      case Values::kTies:
        input[i] = base + i / c.channels % 2;
        break;
      case Values::kExtreme:
        input[i] = base < 0 ? -128 : 127;
        break;
    }
  }
  int input_dims[]       = {4, c.batches, c.in_h, c.in_w, c.channels};
  int output_dims[]      = {4, c.batches, out_h, out_w, c.channels};
  const int zero_point   = rng.Uniform(-128, 127);
  TfLiteTensor tensors[] = {
      CreateQuantizedTensor(input, IntArrayFromInts(input_dims), 0.05f, zero_point),
      CreateQuantizedTensor(expected, IntArrayFromInts(output_dims), 0.05f, zero_point),
  };
  TfLitePoolParams params = {};
  params.padding          = c.padding;
  params.stride_height    = c.stride;
  params.stride_width     = c.stride;
  params.filter_height    = c.filter_h;
  params.filter_width     = c.filter_w;
  params.activation       = c.activation;

  Log("average pool %dx%dx%dx%d, filter %dx%d stride %d padding %d act %d values %d: ", c.batches,
      c.in_h, c.in_w, c.channels, c.filter_h, c.filter_w, c.stride, c.padding, c.activation,
      static_cast<int>(c.values));
  int inputs[]  = {1, 0};
  int outputs[] = {1, 1};
  return CompareKernels(tflite::Register_AVERAGE_POOL_2D(),
                        coralnpu_v2::opt::litert_micro::Register_AVERAGE_POOL_2D(), tensors,
                        IntArrayFromInts(inputs), IntArrayFromInts(outputs), &params, actual,
                        /*expect_faster=*/!c.fallback && size >= 64);
}

}  // namespace

int main() {
  Rng rng(7);
  const Case cases[] = {
      // DS-CNN, ResNet-8 and person detection
      {1, 25, 5, 64, 25, 5, 25, kTfLitePaddingValid, kTfLiteActNone},
      {1, 8, 8, 64, 8, 8, 8, kTfLitePaddingValid, kTfLiteActNone},
      {1, 3, 3, 256, 3, 3, 2, kTfLitePaddingValid, kTfLiteActNone},
      // Rounding ties and clamped activations
      {1, 8, 8, 255, 8, 8, 1, kTfLitePaddingValid, kTfLiteActNone, Values::kTies},
      {1, 3, 6, 40, 3, 6, 1, kTfLitePaddingValid, kTfLiteActNone, Values::kTies},
      {1, 4, 4, 100, 4, 4, 1, kTfLitePaddingValid, kTfLiteActRelu, Values::kTies},
      {1, 4, 4, 100, 4, 4, 1, kTfLitePaddingValid, kTfLiteActRelu6},
      {1, 5, 4, 33, 5, 4, 1, kTfLitePaddingValid, kTfLiteActReluN1To1},
      // Extreme sums at 256 pixels, where int16 is full, and above
      {1, 16, 16, 40, 16, 16, 1, kTfLitePaddingValid, kTfLiteActNone, Values::kExtreme},
      {1, 20, 26, 31, 20, 26, 1, kTfLitePaddingValid, kTfLiteActNone, Values::kExtreme},
      // Single pixel, batches, window larger than image
      {1, 1, 1, 17, 1, 1, 1, kTfLitePaddingValid, kTfLiteActNone},
      {3, 4, 7, 20, 4, 7, 1, kTfLitePaddingValid, kTfLiteActRelu},
      {1, 3, 5, 24, 8, 8, 8, kTfLitePaddingSame, kTfLiteActNone},
      // Several windows, and one that leaves part of the image out, fall back
      {1, 8, 8, 16, 2, 2, 2, kTfLitePaddingValid, kTfLiteActNone, Values::kRandom, true},
      {1, 8, 8, 16, 8, 6, 8, kTfLitePaddingValid, kTfLiteActNone, Values::kRandom, true},
      {1, 8, 8, 16, 3, 3, 8, kTfLitePaddingSame, kTfLiteActNone, Values::kRandom, true},
  };
  int failures = 0;
  for (const Case &c : cases) {
    failures += TestCase(rng, c);
  }
  for (int i = 0; i < 20; ++i) {
    const int h  = rng.Uniform(1, 12);
    const int w  = rng.Uniform(1, 12);
    const Case c = {
        rng.Uniform(1, 2),   h, w, rng.Uniform(1, 50), h, w, 1, kTfLitePaddingValid,
        kActivations[i % 4],
    };
    failures += TestCase(rng, c);
  }
  Log("average_pool_test: %d failing cases\n", failures);
  return failures;
}
