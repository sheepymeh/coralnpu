#include "sw/opt/litert-micro/add.h"

#include <riscv_vector.h>

#include <utility>

#include "sw/opt/litert-micro/accumulator_util.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace coralnpu_v2::opt::litert_micro {

namespace {

struct Input {
  const int8_t *values;
  int32_t zero_point;
  int32_t multiplier;
  int shift;

  // TFLM scales by 2^20 * scale / (2 * larger scale), so larger-scale input by exactly 2^19
  bool IsLarger() const { return multiplier == 1 << 30 && shift == 0; }
};

// TFLM's OpDataAdd::left_shift for int8, done partly by a widening multiply
constexpr int kLeftShift     = 20;
constexpr int kWideningShift = 14;

// (values - zero_point) << shift
vint16m4_t LoadInput(const int8_t *values, int32_t zero_point, int shift, size_t vl) {
  const vint16m4_t x = __riscv_vwsub_vx_i16m4(__riscv_vle8_v_i8m2(values, vl), zero_point, vl);
  return __riscv_vsll_vx_i16m4(x, shift, vl);
}

void AddInt8(const tflite::OpDataAdd &data, int size, const Input &smaller, const Input &larger,
             int8_t *out) {
  // vnclip rounds ties up, TFLM away from zero, so -1 for negative values
  // Not needed if they clamp to output_activation_min anyway
  const bool round_down = data.output_shift < 0 && data.output_offset > data.output_activation_min;
  for (int i = 0; i < size;) {
    const size_t vl = __riscv_vsetvl_e8m2(size - i);
    const vint16m4_t a =
        LoadInput(smaller.values + i, smaller.zero_point, kLeftShift - kWideningShift, vl);
    const vint16m4_t b =
        LoadInput(larger.values + i, larger.zero_point, kLeftShift - 1 - kWideningShift, vl);
    vint32m8_t sum = ScaleExact(__riscv_vwmul_vx_i32m8(a, 1 << kWideningShift, vl),
                                smaller.multiplier, -smaller.shift, vl);
    sum            = __riscv_vwmacc_vx_i32m8(sum, 1 << kWideningShift, b, vl);

    sum = __riscv_vsmul_vx_i32m8(sum, data.output_multiplier, __RISCV_VXRM_RNU, vl);
    if (round_down) {
      sum = __riscv_vadd_vv_i32m8(sum, __riscv_vsra_vx_i32m8(sum, 31, vl), vl);
    }
    vint16m4_t out16 = __riscv_vnclip_wx_i16m4(sum, -data.output_shift, __RISCV_VXRM_RNU, vl);
    out16            = __riscv_vsadd_vx_i16m4(out16, data.output_offset, vl);
    vint8m2_t out8   = __riscv_vnclip_wx_i8m2(out16, 0, __RISCV_VXRM_RNU, vl);
    out8             = __riscv_vmax_vx_i8m2(out8, data.output_activation_min, vl);
    out8             = __riscv_vmin_vx_i8m2(out8, data.output_activation_max, vl);
    __riscv_vse8_v_i8m2(out + i, out8, vl);
    i += vl;
  }
}

TfLiteStatus AddEval(TfLiteContext *context, TfLiteNode *node) {
  // On the stack as op data may be in slow external memory and int8 stores force reloads of it
  const tflite::OpDataAdd data = *static_cast<const tflite::OpDataAdd *>(node->user_data);
  const TfLiteEvalTensor *input1 =
      tflite::micro::GetEvalInput(context, node, tflite::kAddInputTensor1);
  const TfLiteEvalTensor *input2 =
      tflite::micro::GetEvalInput(context, node, tflite::kAddInputTensor2);
  TfLiteEvalTensor *output = tflite::micro::GetEvalOutput(context, node, tflite::kAddOutputTensor);
  if (output->type != kTfLiteInt8 || data.requires_broadcast) {
    return tflite::Register_ADD().invoke(context, node);
  }
  Input smaller = {tflite::micro::GetTensorData<int8_t>(input1), -data.input1_offset,
                   data.input1_multiplier, data.input1_shift};
  Input larger  = {tflite::micro::GetTensorData<int8_t>(input2), -data.input2_offset,
                   data.input2_multiplier, data.input2_shift};
  if (smaller.IsLarger()) {
    std::swap(smaller, larger);
  }
  AddInt8(data, tflite::micro::GetTensorShape(output).FlatSize(), smaller, larger,
          tflite::micro::GetTensorData<int8_t>(output));
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_ADD() {
  TFLMRegistration registration = tflite::Register_ADD();
  registration.invoke           = AddEval;
  return registration;
}

}  // namespace coralnpu_v2::opt::litert_micro
