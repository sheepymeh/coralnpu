#include "sw/opt/litert-micro/mean.h"

#include <cmath>
#include <cstdint>

#include "sw/opt/test/kernel_runner.h"
#include "sw/opt/test/test_util.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/test_helpers.h"

namespace {

using tflite::testing::CreateQuantizedTensor;
using tflite::testing::CreateTensor;
using tflite::testing::IntArrayFromInts;

struct Case {
  int batches, h, w, channels;
  float scale;  // input over output
  int32_t axes[2] = {1, 2};
  bool keep_dims  = true;
  bool ties       = false;  // sums are pixels / 2 away from a multiple of pixels
};

constexpr int kMaxSize = 32 * 1024;

alignas(16) int8_t input[kMaxSize];
alignas(16) int8_t expected[kMaxSize];
alignas(16) int8_t actual[kMaxSize];

int TestCase(Rng &rng, const Case &c) {
  const int size = c.batches * c.h * c.w * c.channels;
  if (size > kMaxSize) {
    Log("mean case larger than the test buffers\n");
    return 1;
  }
  for (int i = 0; i < size; ++i) {
    input[i] = c.ties ? (i % c.channels * 37) % 255 - 128 + i / c.channels % 2 : rng.Int8();
  }
  const int dims[]  = {c.batches, c.h, c.w, c.channels};
  int input_dims[]  = {4, dims[0], dims[1], dims[2], dims[3]};
  int axes_dims[]   = {1, 2};
  int output_dims[] = {4, dims[0], dims[1], dims[2], dims[3]};
  for (const int32_t axis : c.axes) {
    output_dims[axis + 1] = 1;
  }
  if (!c.keep_dims) {
    output_dims[0] = 2;
    output_dims[2] = c.channels;
  }
  TfLiteTensor tensors[] = {
      CreateQuantizedTensor(input, IntArrayFromInts(input_dims), c.scale, rng.Uniform(-128, 127)),
      CreateTensor(c.axes, IntArrayFromInts(axes_dims)),
      CreateQuantizedTensor(expected, IntArrayFromInts(output_dims), 1.0f, rng.Uniform(-128, 127)),
  };
  tensors[1].allocation_type = kTfLiteMmapRo;
  TfLiteReducerParams params = {c.keep_dims};

  Log("mean %dx%dx%dx%d axes %ld,%ld scale %f keep dims %d ties %d: ", c.batches, c.h, c.w,
      c.channels, c.axes[0], c.axes[1], static_cast<double>(c.scale), c.keep_dims, c.ties);
  int inputs[]          = {2, 0, 1};
  int outputs[]         = {1, 2};
  const bool vectorized = c.axes[0] + c.axes[1] == 3;
  return CompareKernels(tflite::Register_MEAN(), coralnpu_v2::opt::litert_micro::Register_MEAN(),
                        tensors, IntArrayFromInts(inputs), IntArrayFromInts(outputs), &params,
                        actual, /*expect_faster=*/vectorized);
}

}  // namespace

int main() {
  Rng rng(8);
  const Case cases[] = {
      // MobileNet's global average, axes in either order, without keeping dimensions
      {1, 7, 7, 256, 0.00119163f / 0.00117914f},
      {1, 7, 7, 256, 0.7f, {2, 1}},
      {2, 5, 3, 40, 0.9f, {1, 2}, false},
      // Rounding ties of both signs
      {1, 8, 8, 255, 1.0f, {1, 2}, true, true},
      {1, 4, 4, 100, 3.0f, {1, 2}, true, true},
      // Multipliers that shift left and saturate
      {1, 1, 1, 33, 3.0f},
      {1, 7, 7, 64, 100.0f},
      // More than 256 pixels, vector tails, a multiplier close to zero
      {1, 20, 26, 31, 1.3f},
      {1, 30, 1, 1, 0.8f},
      {1, 6, 6, 20, 1e-9f},
      // Other axes fall back
      {2, 4, 6, 10, 0.9f, {2, 3}},
      {3, 4, 6, 10, 0.9f, {0, 1}},
  };
  int failures = 0;
  for (const Case &c : cases) {
    failures += TestCase(rng, c);
  }
  for (int i = 0; i < 20; ++i) {
    const Case c = {rng.Uniform(1, 2), rng.Uniform(1, 12), rng.Uniform(1, 12), rng.Uniform(1, 80),
                    std::exp2(rng.Uniform(-80, 20) / 10.0f)};
    failures += TestCase(rng, c);
  }
  Log("mean_test: %d failing cases\n", failures);
  return failures;
}
