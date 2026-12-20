load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "quantize",
    srcs = ["quantize.cc"],
    hdrs = ["quantize.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)
