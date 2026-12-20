load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "quantize",
    srcs = ["quantize.cc"],
    hdrs = ["quantize.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "dequantize",
    srcs = ["dequantize.cc"],
    hdrs = ["dequantize.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "dot",
    srcs = ["dot.cc"],
    hdrs = ["dot.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "rope",
    srcs = ["rope.cc"],
    hdrs = ["rope.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "vector_math",
    hdrs = ["vector_math.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "silu_mul",
    srcs = ["silu_mul.cc"],
    hdrs = ["silu_mul.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
    deps = [":vector_math"],
)

cc_library(
    name = "layer_norm",
    srcs = ["layer_norm.cc"],
    hdrs = ["layer_norm.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "gelu_erf",
    srcs = ["gelu_erf.cc"],
    hdrs = ["gelu_erf.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
    deps = [":vector_math"],
)

cc_library(
    name = "rms_norm",
    srcs = ["rms_norm.cc"],
    hdrs = ["rms_norm.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

cc_library(
    name = "argmax",
    srcs = ["argmax.cc"],
    hdrs = ["argmax.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)
