# Configuring ITCM and DTCM size

CoralNPU defaults to 8 KiB ITCM and 32 KiB DTCM, or 1 MiB each in the `highmem` config.
This guide is for non-standard ITCM/DTCM sizes.

## Generate the core

Pass `--itcmSizeKBytes` and `--dtcmSizeKBytes` to `EmitCore`, and select the
address map with `--memoryMap` (see [Update the memory map](#update-the-memory-map)).

You can add a target to `hdl/chisel/src/coralnpu/prod/BUILD`,
e.g. for a core with 16 KiB ITCM and 256 KiB DTCM:

```starlark
chisel_cc_library(
    name = "rvv_core_mini_itcm16kb_dtcm256kb_axi_prod_cc_library",
    chisel_lib = "//hdl/chisel/src/coralnpu:coralnpu",
    emit_class = "coralnpu.EmitCore",
    extra_outs = [
        "VRvvCoreMini_ITCM16KB_DTCM256KBAxi_parameters.h",
        "RvvCoreMini_ITCM16KB_DTCM256KBAxi.zip",
    ],
    gen_flags = [
        "--moduleName=RvvCoreMini",
        "--memoryMap=highmem",
        "--itcmSizeKBytes=16",
        "--dtcmSizeKBytes=256",
    ] + RVV_CORE_MINI_AXI_COMMON_GEN_FLAGS,
    module_name = "RvvCoreMini_ITCM16KB_DTCM256KBAxi",
    vopts = RVV_CORE_MINI_AXI_VOPTS,
)
```

Generate the RTL and its resource archive:

```sh
bazel build \
  //hdl/chisel/src/coralnpu/prod:RvvCoreMini_ITCM16KB_DTCM256KBAxi.sv \
  //hdl/chisel/src/coralnpu/prod:RvvCoreMini_ITCM16KB_DTCM256KBAxi.zip
```

Custom sizes change the generated module name, to
`<moduleName>_ITCM<n>KB_DTCM<n>KBAxi`, or `<moduleName>HighmemAxi` for 1024 KiB
each with `--memoryMap=highmem`. Update the integration to use both the new module name and its matching
RTL and resource archive.

## Update the memory map

`--memoryMap` sets the base addresses and the largest sizes that fit:

| `--memoryMap` | ITCM base | DTCM base | Core CSR base | Max ITCM / DTCM |
| --- | --- | --- | --- | --- |
| `default` (default) | `0x00000000` | `0x00010000` | `0x00030000` | 64 / 128 KiB |
| `highmem` | `0x00000000` | `0x00100000` | `0x00200000` | 1024 / 1024 KiB |

`EmitCore` rejects sizes above the selected map's limits. DTCM must be a
power of two, as its bank select uses address bits. Update the surrounding
system's address map, loader and any software that uses these addresses.

## Build matching firmware

Set the same sizes on the `coralnpu_v2_binary` target. For the 16/256 example:

```starlark
coralnpu_v2_binary(
    name = "firmware",
    srcs = ["firmware.cc"],
    itcm_size_kbytes = 16,
    dtcm_size_kbytes = 256,
    memory_map = "highmem",
)
```

Set `memory_map` to the core's `--memoryMap`, the rule otherwise picks
`highmem` for any non-default size.

The rule generates a matching linker script unless a custom one is supplied.
The default stack is only 128 bytes, set `stack_size_bytes` and `heap_size`
to suit the program. The default linker script places both code and read-only
data in ITCM.

Check the linked ELF's load addresses and section sizes:

```sh
readelf -lW firmware.elf
size -A firmware.elf
```
