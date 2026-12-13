load("//hdl/chisel/src/coralnpu:flags.bzl", "VME_CORE_MINI_AXI_COMMON_GEN_FLAGS", "VME_CORE_MINI_AXI_VOPTS")
load("//rules:chisel.bzl", "chisel_cc_library")
load("//rules:coco_tb.bzl", "verilator_cocotb_model")
load("//rules:coralflow_test.bzl", "coralflow_test")
load("//rules:coralnpu_v2.bzl", "coralnpu_v2_binary")
load("//tests/cocotb:build_defs.bzl", "VERILATOR_BUILD_ARGS")

package(default_visibility = ["//visibility:public"])

chisel_cc_library(
    name = "core",
    chisel_lib = "//hdl/chisel/src/coralnpu:coralnpu",
    emit_class = "coralnpu.EmitCore",
    gen_flags = [
        "--moduleName=VmeCoreMini",
        "--itcmSizeKBytes=8",
        "--dtcmSizeKBytes=32",
        "--numProgrammableHpmCounters=29",
        "--enableHpmEvents=true",
        "--enableDma=True",
        "--tcmMaxExtraLatency=15",
    ] + VME_CORE_MINI_AXI_COMMON_GEN_FLAGS,
    module_name = "VmeCoreMiniAxi",
    vopts = VME_CORE_MINI_AXI_VOPTS,
)

verilator_cocotb_model(
    name = "model",
    cflags = VERILATOR_BUILD_ARGS + [
        "-DZVT_ON",
        "-DZVTBF16FMM_ON",
        "-DZVTI16I32MM_ON",
    ],
    hdl_toplevel = "VmeCoreMiniAxi",
    trace = False,
    verilog_source = ":VmeCoreMiniAxi.sv",
    vlt_tpl = "//coralnpu_test_utils:dispatch.vlt.tpl",
    deps = ["//hdl/verilog:sram_backdoor"],
)

# One ELF per kernel group, all sharing the counter harness
KERNEL_GROUPS = {
    "dma": [],
    "scalar": [],
    "vector": [],
    "vme": [],
}

[
    coralnpu_v2_binary(
        name = group,
        srcs = [
            "harness.cc",
            group + ".cc",
        ],
        hdrs = ["harness.h"],
        deps = deps,
    )
    for group, deps in KERNEL_GROUPS.items()
]

[
    coralflow_test(
        name = test,
        size = "medium",
        srcs = ["hpm_events_test.py"],
        data = [":%s.elf" % group for group in KERNEL_GROUPS],
        hdl_toplevel = "VmeCoreMiniAxi",
        targets = ["verilator"],
        testcases = [test],
        verilator_model = ":model",
        deps = ["@bazel_tools//tools/python/runfiles"],
    )
    for test in [
        "counters_test",
        "delay_test",
        "tcm_latency_test",
    ]
]
