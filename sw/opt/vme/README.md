# VME kernels for LiteRT Micro

Int8 `CONV_2D`, `DEPTHWISE_CONV_2D` and `FULLY_CONNECTED` kernels that run their
multiply-accumulates on the CoralNPU matrix unit (VME, Zvt v0.4), bit-exact with TFLM's reference
kernels.

## Usage

Register the kernels in place of TFLM's, the model needs no changes:

```cpp
#include "sw/opt/vme/conv.h"
#include "sw/opt/vme/fully_connected.h"

tflite::MicroMutableOpResolver<4> ops;
ops.AddConv2D(coralnpu_v2::opt::vme::Register_CONV_2D());
ops.AddDepthwiseConv2D(coralnpu_v2::opt::vme::Register_DEPTHWISE_CONV_2D());
ops.AddFullyConnected(coralnpu_v2::opt::vme::Register_FULLY_CONNECTED());
```

Depend on `//sw/opt/vme:conv` and `//sw/opt/vme:fully_connected`. Depthwise convolutions have no
reduction across channels to map onto tiles, except with one input channel, where they equal a
`CONV_2D` with transposed weights. Only those run on the VME, the others use the RVV kernel of
`//sw/opt/litert-micro:depthwise_conv`.

The binaries only run on cores built with the VME (`VmeCoreMini`), matrix instructions trap
elsewhere. The kernels expect `mstatus.MS` to be enabled, which the VME's reset state does.

## Design

Both ops become an int8 GEMM, `out[pixels or rows][channels] = lhs x weights^T`:

- `GemmBlock` computes 32x32 int32 blocks in the four int32 tiles, 8 depth per step. Strided
  segment loads (`vlsseg8e8`) read 8 bytes of 16 rows into 8 registers, which is the operand layout
  of `vtmms` (even depth in one register group, odd in the next), so neither operand is transposed.
  Each 16-row half of the lhs has its own start, row depth can be split into runs, and halves with
  no rows or columns are not loaded
- Weights are read in place from the flatbuffer when depth is a multiple of 8. Only a last block of
  fewer than 32 output channels is copied, or all weights if depth is not a multiple of 8
- The input zero point is folded into the bias at prepare time, so the GEMM is signed int8 x int8
  (`vtmms` with `vtype.altfmt`)
- Convolutions with a multiple of 8 input channels and no width dilation read the filter windows of
  16 output pixels in one output row in place, one run per filter row. Other blocks gather 32
  im2col rows with strided segment loads and stores. 1x1 stride 1 convolutions treat the image as
  one row of pixels. Inputs are read from a zero-point padded copy when windows reach outside the
  image or gathers of filter rows that are not a multiple of 8 bytes would read past it
- `Requantize` reads the block straight from the tiles (`vtmv.v.t`) and matches
  `MultiplyByQuantizedMultiplier` exactly on RVV, including TFLM's rounding of negative ties away
  from zero

Arena use per op is, as scratch, 32 rows of padded depth when some blocks need im2col plus any
padded input copy, and 4 bytes per output channel (12 for per-tensor `FULLY_CONNECTED`) plus any
weight copy as persistent memory.

Not covered yet, falling back to TFLM's reference kernel: grouped convolutions, int4,
non-constant or compressed weights, int16 activations and `FULLY_CONNECTED` weights with a zero
point.

## Tests

```sh
bazel test //sw/opt/vme/test:all
```

Each test is a device ELF run on Spike with the Zvt extensions by
[spike_runner.cc](test/spike_runner.cc), which prints the device's log. Other packages can define
such tests with `spike_test` from [spike_test.bzl](test/spike_test.bzl). The kernel tests compare
against TFLM's reference kernels on model-like and random shapes, the GEMM test checks
`GemmBlock` and `Requantize` against scalar code. Building Spike needs `dtc` (device-tree-compiler)
on the PATH.
