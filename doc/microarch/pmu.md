# Performance Monitoring Unit (PMU)

## Overview

CoralNPU implements the RISC-V base counters (`mcycle`, `minstret`), optional programmable HPM
counters (`mhpmcounter3`-`mhpmcounter31`, selected by `mhpmevent3`-`mhpmevent31`), counter-inhibit
control (`mcountinhibit`), Debug Mode stop-count gating (`dcsr.stopcount`) and the unprivileged
read-only Zicntr/Zihpm shadows (`cycle`, `instret`, `hpmcounterN`) in `HartPmu`
(`hdl/chisel/src/coralnpu/HartPmu.scala`). `Csr` forwards counter CSR accesses to it, and
`PmuCsrAddress` in `hdl/chisel/src/coralnpu/CsrAddress.scala` decodes the counter address space.

## Configuration

No programmable HPM counters are enabled by default.
Set `Parameters.numProgrammableHpmCounters` or `EmitCore --numProgrammableHpmCounters=N`.
Each `mhpmevent` selects one event from the table below.

## Control Registers

| CSR | Address | Access | Description | RTL |
| --- | --- | --- | --- | --- |
| `mcountinhibit` | `0x320` | RW (WARL) | Inhibits increments of `mcycle` (`CY`, bit 0), `minstret` (`IR`, bit 2) and each implemented HPM counter (bit N) while allowing explicit CSR writes. Bit 1 (`TM`) and unimplemented counters are hardwired `0`, so the mask is `0x5` without programmable counters. | `HartPmu`: `mcountinhibit`, `countinhibitMask`. `IR` gating is delayed one cycle (`minstretInhibitDelayed`) to match `RetirementBuffer` latency |
| `mhpmevent3`-`mhpmevent31` | `0x323`-`0x33F` | RW (WARL) | Event selector of the matching HPM counter. Unsupported event IDs read back as `0` (disabled). | `HartPmu`: `selectors`, `selectorWriteData` |
| `dcsr.stopcount` | `0x7B0[10]` | RW (Debug) | Freezes `mcycle` while in or entering Debug Mode so debugger halts, single-step entry cycles, and abstract accesses do not inflate measurements. `minstret` remains ungated so single-stepped Machine-Mode instructions draining through `RetirementBuffer` are counted. Programmable HPM counters are not gated either, so they keep counting in Debug Mode. | `Csr`: `pmu.stopCycle := (in_debug \|\| entering_debug_mode) && dcsr.stopcount`, `HartPmu` gates the `mcycle` increment with `io.csr.stopCycle` |

## Counters

| Counter | CSR Address | Width | Description | RTL |
| --- | --- | --- | --- | --- |
| `mcycle` / `mcycleh` | `0xB00` / `0xB80` (RW) | 64-bit | Counts core clock cycles unless inhibited or stopped. Explicit CSR writes override the increment. | `HartPmu`: `mcycle` |
| `minstret` / `minstreth` | `0xB02` / `0xB82` (RW) | 64-bit | Counts retired instructions (`0..retirementLanes`/cycle). Explicit CSR writes mask retirement updates on the next cycle to match retirement latency. | `RetirementBuffer.io.nRetired` -> `SCore`: `pmu.io.events.nRetired` -> `HartPmu`: `minstretWrittenDelayed`, `nRetired` |
| `mhpmcounterN` / `mhpmcounterNh` | `0xB03`-`0xB1F` / `0xB83`-`0xB9F` (RW) | 64-bit | Counts the event selected by `mhpmeventN`, for implemented `N` | `HartPmu`: `counters` |
| `cycle`, `instret`, `hpmcounterN` and high halves | `0xC00`-`0xC1F` / `0xC80`-`0xC9F` (RO) | 64-bit | Unprivileged read-only aliases of the machine counters. Writes trap (`mcause = 2`). | `PmuCsrAddress.decode`, `CsrAddress.canAccess` |
| `time` / `timeh` | `0xC01` / `0xC81` | N/A | Intentionally unimplemented, accesses raise an illegal-instruction exception (`mcause = 2`). | `PmuCsrAddress.decode` excludes slot 1 |

High halves and `mstatush` trap on RV64 (`CsrAddress.isSupported`).

## HPM events

HPM events are disabled by default. Set `Parameters.enableHpmEvents = true`
or `EmitCore --enableHpmEvents=true` to enable, which needs
`numProgrammableHpmCounters > 0`. Event 16 also needs `enableRvv`,
event 17 `enableDma` and events 18-19 `enableVme`.

Event 0 disables a counter.

### Dispatch and capacity events

| ID | Event | Increment |
| --- | --- | --- |
| 2 | LSU queue full cycles | One per cycle when next eligible load/store cannot be enqueued because the LSU queue is full |
| 3 | No-dispatch cycles | One per cycle in which no instruction dispatches |
| 4 | LSU busy, no dispatch | Event 3 while the LSU holds queued or in-flight work. Upper bound on memory-bound cycles |
| 16 | RVV queue full cycles | One per cycle when next eligible vector instruction cannot be enqueued because the RVV queue is full |
| 18 | VME queue full cycles | One per cycle the oldest uop awaiting RVV backend dispatch targets the VME and the VME reservation station is full |
| 20 | Retirement buffer full cycles | One per cycle when next eligible instruction cannot dispatch because the retirement buffer has no entry left for it |

### LSU and DTCM events

| ID | Event | Increment |
| --- | --- | --- |
| 1 | LSU requests | # memory instructions admitted to LSU queue, excluding `FENCE.I` and tile loads/stores without active elements, which are not enqueued |
| 5 | DTCM read bytes | Requested bytes per accepted LSU read to the DTCM region |
| 6 | DTCM write bytes | Enabled bytes per accepted LSU write to the DTCM region according to mask |
| 7 | DTCM conflict cycles | One per cycle an LSU request to the DTCM region waits with `ready=0`, e.g. losing bank arbitration or waiting for a bank response to drain |
| 14 | LSU bus transfers | # LSU transactions accepted by the bus, not necessarily complete |
| 15 | LSU bus wait cycles | Per cycle, # LSU transactions accepted but not yet answered, plus 1 while a request is stalled (`valid && !ready`). Sums to total bus latency across transactions |

### External memory events

| ID | Event | Increment |
| --- | --- | --- |
| 8 | External read bytes | Requested bytes per accepted external LSU read |
| 9 | External write bytes | Enabled bytes per accepted external LSU write according to mask |
| 10 | External transfers | # external LSU requests accepted by the bus |
| 11 | External occupancy | Per cycle, # external LSU requests accepted but not yet answered, plus 1 while one is stalled (`valid && !ready`). Divided by event 10, mean external latency |
| 12 | External busy cycles | One per cycle event 11 is nonzero |
| 13 | No dispatch, external outstanding | Event 3 while event 11 is nonzero, i.e. exposed external latency |

### DMA and VME events

| ID | Event | Increment |
| --- | --- | --- |
| 17 | DMA busy cycles | One per cycle the in-core DMA (`enableDma`) runs or queues a transfer, not the SoC's `DmaEngine` |
| 19 | VME busy cycles | One per cycle the VME holds uops in its reservation station, processing elements, or load, store and retire FIFOs |

### Capacity stall cycles

Events 2, 16 and 20 increment at most one per cycle when an instruction is next in dispatch
order, all other eligibility checks pass (scoreboards, control and vector checks), and the only
reason it cannot continue is that there is no entry left after older instructions. Event 20
counts a missing retirement-buffer entry, events 2 and 16 a missing queue entry when the
retirement buffer has space, so the three are disjoint. A vector load or store blocked by both
queues counts as event 16. Older instructions may still dispatch in the same cycle, so these events
are not subsets of event 3.

Event 18 is a cause further down the vector pipeline. RVV and VME instructions share the RVV
queue, which feeds an in-order backend dispatch, so a full VME reservation station stalls all
backend dispatch. Vector instructions also hold retirement-buffer entries until they retire, and
with the default sizes the retirement buffer fills first, so the stall usually appears as event 20
rather than event 16. The reservation station is not empty while event 18 counts, so event 18
never exceeds event 19.

### Cycle breakdown

Events 13, 4 and 3 nest, so each cycle falls in one of: dispatch (cycles minus event 3),
non-memory stalls (3 minus 4), LSU stalls on local memory or LSU processing (4 minus 13)
and exposed external latency (13). Event 12 minus event 13 is external latency hidden behind
dispatch, and event 15 minus event 11 is LSU occupancy for core-local regions.

### Counting boundaries

- Requests count once per instruction, including later-flushed requests.
- Transfers count on `fire` (`valid && ready`).
- DTCM and external events observe the LSU TL-UL request channel and classify requests by address.
  Requests outside the ITCM, DTCM, CSR and DMA regions are external, including MMIO.
- Occupancy counts from first `valid` to response, so it includes request-channel stalls and
  can add more than 1 per cycle, exceeding elapsed cycles, when requests are pipelined.
- LSU bus events cover every request on the LSU TL-UL port, regardless of destination.
- DMA transfers and instruction fetch do not use the LSU port, only event 17 observes DMA.
- Events count on the gated core clock, so like `mcycle` they stop while `WFI` gates it.

## Usage

- Drain measured requests before freezing counters
- Read back `mcountinhibit` after changing it
- Keep counters frozen while reading RV32 halves

## Validation

```sh
bazel test \
  //hdl/chisel/src/coralnpu:coralnpu_hart_pmu_tests \
  //hdl/chisel/src/coralnpu:coralnpu_csr_tests \
  //hdl/chisel/src/coralnpu:coralnpu_dispatch_tests \
  //tests/cocotb/csr_test:csr_test_verilator \
  //tests/cocotb/hpm_events:counters_test_verilator \
  //tests/cocotb/hpm_events:delay_test_verilator \
  //tests/cocotb/hpm_events:tcm_latency_test_verilator --build_tests_only
```
