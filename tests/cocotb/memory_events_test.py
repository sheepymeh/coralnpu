# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Validate memory events end to end with kernels of known memory behaviour."""

import dataclasses
import json
import os
from pathlib import Path

from bazel_tools.tools.python.runfiles import runfiles
import cocotb
import numpy as np

from coralnpu_test_utils.coralflow.runner import (
    coralflow_main,
    coralflow_test,
)

# Memory event names in ID order, starting at 1
EVENTS = (
    "lsu_requests",
    "lsu_queue_full",
    "no_dispatch",
    "lsu_busy_no_dispatch",
    "dtcm_read_bytes",
    "dtcm_write_bytes",
    "dtcm_conflicts",
    "external_read_bytes",
    "external_write_bytes",
    "external_transfers",
    "external_occupancy",
    "external_busy",
    "no_dispatch_external",
    "bus_transfers",
    "bus_wait",
    "rvv_queue_full",
    "dma_busy",
)
MAX_EVENTS = 29
EXTERNAL = 0x20000000
TRANSFERS = 32
READ_DELAY_CYCLES = 8
DMA_BYTES = 4096
# Cycles an external request spends in the core and testbench with no memory delay
READ_BASE_CYCLES = 4
WRITE_BASE_CYCLES = 5


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    kernel: int
    external: bool = False  # LSU traffic goes to external memory
    read_bytes: int = 0
    write_bytes: int = 0
    dependent: bool = False  # each load waits for the previous one
    vector_queue: bool = False  # fills the RVV queue
    dma: bool = False  # DMA copies from external memory during the window
    host_writes: bool = False  # host writes DTCM during the window


CASES = (
    Case("no_memory", 5),
    Case("independent_loads", 0, read_bytes=128),
    Case("pointer_chase", 1, read_bytes=128, dependent=True),
    Case("independent_stores", 2, write_bytes=128),
    Case("vector_loads", 3, read_bytes=512),
    Case("vector_stores", 4, write_bytes=512),
    Case("partial_stores", 6, write_bytes=64),
    Case("vector_compute", 7, vector_queue=True),
    Case("host_conflicts", 0, read_bytes=128, host_writes=True),
    Case("external_loads", 0, True, read_bytes=128),
    Case("external_pointer_chase", 1, True, read_bytes=128, dependent=True),
    Case("external_stores", 2, True, write_bytes=128),
    Case("external_vector_loads", 3, True, read_bytes=512),
    Case("external_partial_stores", 6, True, write_bytes=64),
    Case("dma_copy", 8, read_bytes=128, dma=True),
    Case("dma_external", 9, True, read_bytes=128, dma=True),
)
EXTERNAL_CASES = tuple(c for c in CASES if c.external and not c.dma)


async def _run_case(fixture, case):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/tests/cocotb/memory_events.elf")
    await fixture.load_elf_and_lookup_symbols(
        elf,
        [
            "g_kernel",
            "g_buffer",
            "g_events",
            "g_results",
            "g_scratch",
            "g_dma_dst",
            "g_host_scratch",
        ],
    )
    await fixture.write_word("g_kernel", case.kernel)
    events = np.zeros(MAX_EVENTS, dtype=np.uint32)
    events[:len(EVENTS)] = np.arange(1, len(EVENTS) + 1)
    await fixture.write("g_events", events)
    buffer = "g_scratch"
    if case.external or case.dma:
        buffer = EXTERNAL
        await fixture.write_word("g_buffer", EXTERNAL)
        await fixture.write(
            EXTERNAL, (np.arange(DMA_BYTES) % 256).astype(np.uint8)
        )

    if case.host_writes:
        # coralflow has no API for traffic during a run, drive the AXI slave directly
        axi = fixture.core_mini_axi
        await axi.execute_from(fixture.entry_point)
        done = False

        async def host_writes():
            while not done:
                # Bursts hold the DTCM bank for one cycle per beat
                await fixture.write("g_host_scratch", bytes(256))

        writer = cocotb.start_soon(host_writes())
        await axi.wait_for_halted(timeout_cycles=50000)
        done = True
        await writer
    else:
        await fixture.run_to_halt(timeout_cycles=50000)

    values = await fixture.read(
        "g_results", dtype=np.uint64, shape=(2 + MAX_EVENTS, )
    )
    names = ("cycles", "instructions") + EVENTS
    row = dict(zip(names, (int(value) for value in values)))

    if case.kernel in (2, 4):  # Stores of known values
        size, value = (32, 42) if case.kernel == 2 else (128, 7)
        words = await fixture.read(
            buffer, dtype=np.uint32, shape=(size // 4, )
        )
        assert np.all(words == value), (case.name, words)
    if case.dma:
        source = await fixture.read(EXTERNAL, size=DMA_BYTES)
        copied = await fixture.read("g_dma_dst", size=DMA_BYTES)
        assert np.array_equal(source, copied), case.name
    return row


def _check(case, row, read_delay, write_delay):

    def expect(event, value):
        assert row[event] == value, (case.name, event, row[event], value)

    def holds(condition):
        assert condition, (case.name, row)

    memory = case.read_bytes + case.write_bytes > 0
    transfers = TRANSFERS if memory else 0

    # One bus transfer per admitted request, DMA kernels add register accesses
    expect("lsu_requests", row["bus_transfers"])
    if case.dma:
        holds(row["bus_transfers"] > transfers)
    else:
        expect("bus_transfers", transfers)

    regions = {"dtcm": not case.external, "external": case.external}
    for region, used in regions.items():
        expect(f"{region}_read_bytes", case.read_bytes if used else 0)
        expect(f"{region}_write_bytes", case.write_bytes if used else 0)
    expect("external_transfers", transfers if case.external else 0)

    # Core-local requests take one cycle, plus cycles lost to DTCM arbitration
    local_transfers = row["bus_transfers"] - row["external_transfers"]
    expect(
        "bus_wait",
        row["external_occupancy"] + local_transfers + row["dtcm_conflicts"],
    )
    holds((row["dtcm_conflicts"] > 0) == case.host_writes)

    # Memory delay adds to every external request, DMA traffic queues them further
    if case.external:
        if case.read_bytes:
            latency = read_delay + READ_BASE_CYCLES
        else:
            latency = write_delay + WRITE_BASE_CYCLES
        if case.dma:
            holds(row["external_occupancy"] > transfers * latency)
        else:
            expect("external_occupancy", transfers * latency)
    holds((row["external_busy"] > 0) == case.external)
    holds(row["external_busy"] <= row["external_occupancy"])

    # Stall attribution nests, and only memory work can keep the LSU busy
    holds(
        row["no_dispatch_external"] <= row["lsu_busy_no_dispatch"] <=
        row["no_dispatch"] <= row["cycles"]
    )
    holds(row["no_dispatch_external"] <= row["external_busy"])
    if not memory:
        expect("lsu_busy_no_dispatch", 0)
        expect("lsu_queue_full", 0)

    # Dependent loads stall on data, never on queue space, and expose all latency
    if case.dependent:
        expect("lsu_queue_full", 0)
        expect("external_busy", row["external_occupancy"])
        expect("no_dispatch_external", row["external_busy"])
    elif memory and not case.dma:
        holds(row["lsu_queue_full"] > 0)

    holds((row["rvv_queue_full"] > 0) == case.vector_queue)
    holds((row["dma_busy"] > 0) == case.dma)
    holds(row["dma_busy"] <= row["cycles"])


async def _run_cases(fixture, cases, read_delay, write_delay, output):
    results = {}
    for case in cases:
        row = await _run_case(fixture, case)
        results[case.name] = row
        _check(case, row, read_delay, write_delay)
    output_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if output_dir:
        Path(output_dir,
             output).write_text(json.dumps(results, indent=2) + "\n")


# Run against the model built with --enableMemoryCounters.
@coralflow_test(read_delay_cycles=READ_DELAY_CYCLES)
async def memory_events_counters_test(fixture):
    await _run_cases(
        fixture, CASES, READ_DELAY_CYCLES, 0, "memory_events.json"
    )


# Longer memory delays add one cycle of external latency per cycle of delay.
@coralflow_test(read_delay_cycles=24, write_delay_cycles=16)
async def memory_events_delay_test(fixture):
    await _run_cases(
        fixture, EXTERNAL_CASES, 24, 16, "memory_events_delay.json"
    )


if __name__ == "__main__":
    coralflow_main()
