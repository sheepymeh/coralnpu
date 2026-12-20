load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

# Kernels in plain C are vectorized by the compiler, also in fastbuild
VECTORIZE = [
    "-O3",
    "-mrvv-max-lmul=m8",
]

# Float comparisons and conversions only vectorize without errno, traps and special values
VECTORIZE_FLOAT = VECTORIZE + [
    "-ffinite-math-only",
    "-fno-math-errno",
    "-fno-signed-zeros",
    "-fno-trapping-math",
    # Otherwise GCC moves more constants and loads up than vector registers can hold, and spills
    "-fira-loop-pressure",
    "-fno-schedule-insns",
]

# -ffast-math would also divide by reciprocals and round differently
VECTORIZE_REDUCTIONS = VECTORIZE_FLOAT + ["-fassociative-math"]

cc_library(
    name = "vector_math",
    hdrs = ["vector_math.h"],
    target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
)

[
    cc_library(
        name = name,
        srcs = [name + ".cc"],
        hdrs = [name + ".h"],
        copts = copts,
        target_compatible_with = ["//platforms/cpu:coralnpu_v2"],
        deps = [":vector_math"],
    )
    for name, copts in {
        "argmax": VECTORIZE_FLOAT,
        "dequantize": VECTORIZE,
        "gelu_erf": VECTORIZE_FLOAT,
        "layer_norm": VECTORIZE_REDUCTIONS,
        "project": ["-O3"],
        "quantize": VECTORIZE_REDUCTIONS,
        "rms_norm": VECTORIZE_REDUCTIONS,
        "rope": VECTORIZE + ["-mrvv-max-lmul=m4"],  # spills at m8
        "silu_mul": VECTORIZE_FLOAT,
    }.items()
]

# For //sw/opt/vme, which implements it too
exports_files(["project.h"])
