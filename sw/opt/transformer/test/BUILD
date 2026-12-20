load("//sw/opt/test:kernel_test.bzl", "kernel_test")

package(default_visibility = ["//visibility:public"])

TESTS = [
    "quantize_test",
    "dequantize_test",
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
