load("//sw/opt/test:kernel_test.bzl", "kernel_test")

package(default_visibility = ["//visibility:public"])

# For //sw/opt/vme/test
exports_files(["project_test.cc"])

TESTS = [
    "quantize_test",
    "dequantize_test",
    "rope_test",
    "silu_mul_test",
    "layer_norm_test",
    "gelu_erf_test",
    "rms_norm_test",
    "argmax_test",
    "project_test",
]

[
    kernel_test(
        name = name,
        srcs = [name + ".cc"],
        deps = ["//sw/opt/transformer:" + name.removesuffix("_test")],
    )
    for name in TESTS
]
