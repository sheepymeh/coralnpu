// RVV ADD against TFLM's reference kernel, bit-exact, run on Spike by //sw/opt/vme/test:spike_test.
// Rounding ties of the 2^20-scaled intermediates almost never reach the int8 output, so the tie
// handling is covered by the same formula in //sw/opt/vme/test:gemm_test
#include "sw/opt/litert-micro/add.h"

#include <cmath>
#include <cstdint>

#include "sw/opt/vme/test/kernel_runner.h"
#include "sw/opt/vme/test/test_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/test_helpers.h"

namespace {

using tflite::testing::CreateQuantizedTensor;
using tflite::testing::IntArrayFromInts;

constexpr int kMaxSize = 16 * 1024;

alignas(16) int8_t input1[kMaxSize];
alignas(16) int8_t input2[kMaxSize];
alignas(16) int8_t expected[kMaxSize];
alignas(16) int8_t actual[kMaxSize];
alignas(16) uint8_t arena[16 * 1024];

bool Run(const TFLMRegistration &registration, TfLiteTensor *tensors, const TfLiteAddParams &params,
         uint32_t *instructions) {
  int inputs[]  = {2, 0, 1};
  int outputs[] = {1, 2};
  KernelRunner runner(registration, tensors, IntArrayFromInts(inputs), IntArrayFromInts(outputs),
                      &params, arena, sizeof(arena));
  if (runner.InitAndPrepare() != kTfLiteOk) {
    return false;
  }
  const uint32_t start = Instret();
  const bool ok        = runner.Invoke() == kTfLiteOk;
  *instructions        = Instret() - start;
  return ok;
}

float Scale(Rng &rng) { return std::exp2(-rng.Uniform(0, 70) / 10.0f); }

// size elements, or input2 of one element broadcast to all of them
int TestCase(Rng &rng, int size, bool broadcast, TfLiteFusedActivation activation) {
  for (int i = 0; i < size; ++i) {
    input1[i] = rng.Int8();
    input2[i] = rng.Int8();
  }
  int dims[]             = {1, size};
  int single_dims[]      = {1, 1};
  TfLiteTensor tensors[] = {
      CreateQuantizedTensor(input1, IntArrayFromInts(dims), Scale(rng), rng.Uniform(-128, 127)),
      CreateQuantizedTensor(input2, IntArrayFromInts(broadcast ? single_dims : dims), Scale(rng),
                            rng.Uniform(-128, 127)),
      CreateQuantizedTensor(expected, IntArrayFromInts(dims), Scale(rng), rng.Uniform(-128, 127)),
  };
  TfLiteAddParams params = {};
  params.activation      = activation;

  Log("add %d broadcast %d act %d: ", size, broadcast, activation);
  uint32_t reference_instructions = 0;
  uint32_t rvv_instructions       = 0;
  if (!Run(tflite::Register_ADD(), tensors, params, &reference_instructions)) {
    Log("reference failed\n");
    return 1;
  }
  tensors[2].data.int8 = actual;
  if (!Run(coralnpu_v2::opt::litert_micro::Register_ADD(), tensors, params, &rvv_instructions)) {
    Log("RVV failed\n");
    return 1;
  }
  Log("%lu -> %lu instructions\n", static_cast<unsigned long>(reference_instructions),
      static_cast<unsigned long>(rvv_instructions));
  const int mismatches = CountMismatches(actual, expected, size);
  // Rules out silently taking the reference fallback
  const bool fell_back = !broadcast && size >= 16 && rvv_instructions >= reference_instructions;
  if (fell_back) {
    Log("  RVV kernel not faster than the reference\n");
  }
  return mismatches != 0 || fell_back;
}

}  // namespace

int main() {
  Rng rng(5);
  const TfLiteFusedActivation activations[] = {kTfLiteActNone, kTfLiteActRelu, kTfLiteActRelu6,
                                               kTfLiteActReluN1To1};
  int failures                              = 0;
  // ResNet-8's residual adds, vector tails and a broadcast fallback
  for (const int size : {16384, 8192, 4096, 1, 15, 16, 17, 1000}) {
    failures += TestCase(rng, size, false, activations[rng.Next() % 4]);
  }
  failures += TestCase(rng, 100, true, kTfLiteActNone);
  for (int i = 0; i < 40; ++i) {
    failures += TestCase(rng, rng.Uniform(1, 2000), false, activations[rng.Next() % 4]);
  }
  Log("add_test: %d failing cases\n", failures);
  return failures;
}
