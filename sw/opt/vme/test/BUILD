load("@rules_cc//cc:defs.bzl", "cc_library")
load(":spike_test.bzl", "spike_test")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "test_log",
    hdrs = ["test_log.h"],
)

cc_library(
    name = "test_util",
    srcs = ["test_util.cc"],
    hdrs = ["test_util.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
    deps = [":test_log"],
)

# Host main that runs a test ELF, see spike_test.bzl
cc_library(
    name = "spike_runner",
    srcs = ["spike_runner.cc"],
    deps = [
        ":test_log",
        "//sw/coralnpu_sim:spike_simulator",
        "//tests/verilator_sim:elf",
    ],
    alwayslink = True,
)

cc_library(
    name = "kernel_runner",
    srcs = ["kernel_runner.cc"],
    hdrs = ["kernel_runner.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
    deps = ["@tflite_micro//tensorflow/lite/micro/kernels:kernel_runner"],
)

KERNEL_TEST_DEPS = [
    ":kernel_runner",
    "@tflite_micro//tensorflow/lite/kernels:padding",
    "@tflite_micro//tensorflow/lite/micro:op_resolvers",
    "@tflite_micro//tensorflow/lite/micro:test_helpers",
]

TESTS = {
    "gemm_test": [
        "//sw/opt/vme:gemm",
        "@tflite_micro//tensorflow/lite/kernels/internal:common",
    ],
    "conv_test": ["//sw/opt/vme:conv"] + KERNEL_TEST_DEPS,
    "depthwise_conv_test": [
        "//sw/opt/litert-micro:depthwise_conv",
        "//sw/opt/vme:conv",
    ] + KERNEL_TEST_DEPS,
    "fully_connected_test": ["//sw/opt/vme:fully_connected"] + KERNEL_TEST_DEPS,
}

[
    spike_test(
        name = name,
        srcs = [name + ".cc"],
        deps = deps,
    )
    for name, deps in TESTS.items()
]
