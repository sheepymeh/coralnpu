"""Validate HPM events end to end with kernels of known memory behaviour."""

import json
import os
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias, assert_never

import cocotb
import numpy as np
from bazel_tools.tools.python.runfiles import runfiles

from coralnpu_test_utils.coralflow.runner import (
    coralflow_main,
    coralflow_test,
)
from coralnpu_test_utils.sim_backends.verilator_test_fixture import (
    VerilatorTestFixture,
)

# HPM event names in ID order, starting at 1
EVENTS: Final = (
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
    "vme_queue_full",
    "vme_busy",
    "retire_buffer_full",
)
HPM_COUNTERS: Final = 29
EXTMEM_BASE: Final = 0x20000000
TCM_EXTRA_LATENCY_CSR: Final = 0xC
# (ITCM, DTCM) extra cycles
TCM_LATENCIES: Final = ((1, 0), (2, 0), (4, 0), (15, 0), (0, 1), (0, 15),
                        (4, 4), (15, 15))
# LSU transfers per memory kernel, DMA kernels add register accesses
KERNEL_TRANSFERS: Final = 32
DMA_COPY_BYTES: Final = 4096
# Cycles an external request spends in the core and testbench with no memory delay, 2 of them in
# the testbench handshake (CoreMiniAxiInterface). Measured as external_occupancy /
# KERNEL_TRANSFERS minus the delay: reads at 8 and 24 cycles of delay, writes at 0 and 16
EXTMEM_READ_OVERHEAD_CYCLES: Final = 4
EXTMEM_WRITE_OVERHEAD_CYCLES: Final = 5
# VME accepts an int8 tile multiply every PROCESS_DELAY = TE / 4 = VLEN / 32 cycles
# (rvv_backend_define.svh, VLEN_128)
VME_ISSUE_INTERVAL_CYCLES: Final = 4
# Busy cycles of a single multiply, measured as vme_busy in vme_single
VME_MULTIPLY_LATENCY_CYCLES: Final = 15
# Window cycles before the first uop reaches VME and after it drains, measured as
# cycles - vme_busy, the same in every VME case
VME_WINDOW_IDLE_CYCLES: Final = 9


@dataclass(frozen=True)
class AtLeast:
    bound: int


POSITIVE: Final = AtLeast(1)
ANY: Final = AtLeast(0)
Expected: TypeAlias = int | AtLeast
Row: TypeAlias = dict[str, int]
Fixture: TypeAlias = VerilatorTestFixture
# Events a case does not name, every window stalls dispatch at its fences
DEFAULT_EXPECTED: Final[Mapping[str, Expected]] = {"no_dispatch": POSITIVE}

# Core-local requests, one bus cycle each
LOCAL_TRAFFIC: Final[Mapping[str, Expected]] = {
    "lsu_requests": KERNEL_TRANSFERS,
    "bus_transfers": KERNEL_TRANSFERS,
    "bus_wait": KERNEL_TRANSFERS,
    "lsu_busy_no_dispatch": POSITIVE,
}

# Kernel loads plus descriptor submit and at least one STATUS poll, all while DMA runs
DMA_TRAFFIC: Final[Mapping[str, Expected]] = {
    "lsu_requests": AtLeast(KERNEL_TRANSFERS + 2),
    "bus_transfers": AtLeast(KERNEL_TRANSFERS + 2),
    "lsu_busy_no_dispatch": POSITIVE,
    "lsu_queue_full": ANY,
    # Host bus carries 16 bytes per beat
    "dma_busy": AtLeast(DMA_COPY_BYTES // 16),
}


def _read_latency(fixture: Fixture) -> int:
    delay = int(fixture.core_mini_axi.read_delay_cycles)
    return delay + EXTMEM_READ_OVERHEAD_CYCLES


def _write_latency(fixture: Fixture) -> int:
    delay = int(fixture.core_mini_axi.write_delay_cycles)
    return delay + EXTMEM_WRITE_OVERHEAD_CYCLES


def _external_traffic(latency: int) -> dict[str, Expected]:
    """Requests that leave the core, each outstanding for latency cycles"""
    occupancy = KERNEL_TRANSFERS * latency
    return {
        "lsu_requests": KERNEL_TRANSFERS,
        "bus_transfers": KERNEL_TRANSFERS,
        "external_transfers": KERNEL_TRANSFERS,
        "external_occupancy": occupancy,
        "bus_wait": occupancy,
        "external_busy": POSITIVE,
        "lsu_busy_no_dispatch": POSITIVE,
        "no_dispatch_external": POSITIVE,
    }


async def _run(
    fixture: Fixture,
    group: str,
    kernel: str,
    extmem_buffer: bool = False,
    host_writes: bool = False,
    tcm_latency: int = 0,
) -> Row:
    """Run kernel from group's ELF, return counters by event name"""
    path = f"coralnpu_hw/tests/cocotb/hpm_events/{group}.elf"
    elf = runfiles.Create().Rlocation(path)
    symbols = [
        "g_kernel",
        "g_buffer",
        "g_events",
        "g_results",
        "g_scratch",
        "g_host_scratch",
        kernel,
    ]
    await fixture.load_elf_and_lookup_symbols(
        elf, symbols, optional=False, optional_symbols=["g_dma_dst"]
    )
    await fixture.write_ptr("g_kernel", kernel)
    events = np.zeros(HPM_COUNTERS, dtype=np.uint32)
    events[:len(EVENTS)] = np.arange(1, len(EVENTS) + 1)
    await fixture.write("g_events", events)
    if extmem_buffer:
        await fixture.write_word("g_buffer", EXTMEM_BASE)
        await fixture.write(
            EXTMEM_BASE, (np.arange(DMA_COPY_BYTES) % 256).astype(np.uint8)
        )

    # Loading resets this register
    await fixture.core_mini_axi.write_csr(TCM_EXTRA_LATENCY_CSR, tcm_latency)
    if host_writes:
        # coralflow has no API for traffic during a run, drive the AXI slave directly
        axi = fixture.core_mini_axi
        await axi.execute_from(fixture.entry_point)
        done = False

        async def write_dtcm() -> None:
            while not done:
                # Bursts hold the DTCM bank for one cycle per beat
                await fixture.write("g_host_scratch", bytes(256))

        writer = cocotb.start_soon(write_dtcm())
        await axi.wait_for_halted(timeout_cycles=50000)
        done = True
        await writer
    else:
        await fixture.run_to_halt(timeout_cycles=50000)

    values = await fixture.read(
        "g_results", dtype=np.dtype(np.uint64), shape=(2 + HPM_COUNTERS, )
    )
    names = ("cycles", "instructions") + EVENTS
    return dict(zip(names, (int(value) for value in values)))


def _check_invariants(row: Row) -> None:
    """Relations every kernel satisfies"""
    # One bus transfer per admitted request
    assert row["lsu_requests"] == row["bus_transfers"], row
    # Core-local requests take one cycle, plus cycles lost to DTCM arbitration
    local_transfers = row["bus_transfers"] - row["external_transfers"]
    assert row["bus_wait"] == (
        row["external_occupancy"] + local_transfers + row["dtcm_conflicts"]
    ), row
    assert row["external_busy"] <= row["external_occupancy"], row
    # Stall attribution nests
    assert (
        row["no_dispatch_external"] <= row["lsu_busy_no_dispatch"] <=
        row["no_dispatch"] < row["cycles"]
    ), row
    assert row["no_dispatch_external"] <= row["external_busy"], row
    assert row["dma_busy"] <= row["cycles"], row
    # VME stays busy from its first uop to its last retirement
    assert row["vme_busy"] in (0, row["cycles"] - VME_WINDOW_IDLE_CYCLES), row
    assert row["vme_queue_full"] <= row["vme_busy"], row
    # Capacity stalls are disjoint
    assert (
        row["lsu_queue_full"] + row["rvv_queue_full"] +
        row["retire_buffer_full"] <= row["cycles"]
    ), row


def _check(row: Row, **expected: Expected) -> None:
    """Check invariants and expected events, every other event must stay 0"""
    assert expected.keys() <= set(EVENTS), expected.keys() - set(EVENTS)
    _check_invariants(row)
    for event in EVENTS:
        match expected.get(event, DEFAULT_EXPECTED.get(event, 0)):
            case AtLeast(bound):
                assert row[event] >= bound, (event, row[event], bound)
            case int(value):
                assert row[event] == value, (event, row[event], value)
            case unexpected:
                assert_never(unexpected)


async def _expect_words(
    fixture: Fixture, buffer: str | int, count: int, value: int
) -> None:
    words = await fixture.read(
        buffer, dtype=np.dtype(np.uint32), shape=(count, )
    )
    assert np.all(words == value), words


async def _expect_dma_copy(fixture: Fixture) -> None:
    source = await fixture.read(EXTMEM_BASE, size=DMA_COPY_BYTES)
    copied = await fixture.read("g_dma_dst", size=DMA_COPY_BYTES)
    assert np.array_equal(source, copied)


async def no_memory(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "no_memory")
    _check(row)
    return row


async def independent_loads(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "independent_loads")
    _check(row, **LOCAL_TRAFFIC, dtcm_read_bytes=128, lsu_queue_full=POSITIVE)
    return row


# Each load waits for the previous one, so the LSU queue never fills
async def pointer_chase(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "pointer_chase")
    _check(row, **LOCAL_TRAFFIC, dtcm_read_bytes=128)
    return row


async def independent_stores(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "independent_stores")
    _check(row, **LOCAL_TRAFFIC, dtcm_write_bytes=128, lsu_queue_full=POSITIVE)
    await _expect_words(fixture, "g_scratch", 8, 42)
    return row


async def partial_stores(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "partial_stores")
    _check(row, **LOCAL_TRAFFIC, dtcm_write_bytes=64, lsu_queue_full=POSITIVE)
    return row


async def vector_loads(fixture: Fixture) -> Row:
    row = await _run(fixture, "vector", "vector_loads")
    _check(row, **LOCAL_TRAFFIC, dtcm_read_bytes=512, lsu_queue_full=POSITIVE)
    return row


async def vector_stores(fixture: Fixture) -> Row:
    row = await _run(fixture, "vector", "vector_stores")
    _check(row, **LOCAL_TRAFFIC, dtcm_write_bytes=512, lsu_queue_full=POSITIVE)
    await _expect_words(fixture, "g_scratch", 32, 7)
    return row


# Vector backlog fills the retirement buffer before the RVV queue
async def vector_compute(fixture: Fixture) -> Row:
    row = await _run(fixture, "vector", "vector_compute")
    _check(row, rvv_queue_full=POSITIVE, retire_buffer_full=POSITIVE)
    return row


async def vme_single(fixture: Fixture) -> Row:
    row = await _run(fixture, "vme", "vme_single")
    _check(row, vme_busy=VME_MULTIPLY_LATENCY_CYCLES)
    return row


# 32 independent multiplies, one issued every interval
async def vme_compute(fixture: Fixture) -> Row:
    row = await _run(fixture, "vme", "vme_compute")
    busy = VME_MULTIPLY_LATENCY_CYCLES + (32 - 1) * VME_ISSUE_INTERVAL_CYCLES
    _check(
        row,
        vme_busy=busy,
        vme_queue_full=POSITIVE,
        retire_buffer_full=POSITIVE,
    )
    return row


async def vme_tile_loads(fixture: Fixture) -> Row:
    row = await _run(fixture, "vme", "vme_tile_loads")
    _check(
        row,
        **LOCAL_TRAFFIC,
        dtcm_read_bytes=512,
        lsu_queue_full=POSITIVE,
        vme_busy=POSITIVE,
    )
    return row


async def host_conflicts(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "independent_loads", host_writes=True)
    _check(
        row,
        lsu_requests=KERNEL_TRANSFERS,
        bus_transfers=KERNEL_TRANSFERS,
        bus_wait=POSITIVE,
        lsu_busy_no_dispatch=POSITIVE,
        dtcm_read_bytes=128,
        dtcm_conflicts=POSITIVE,
        lsu_queue_full=POSITIVE,
    )
    return row


async def external_loads(fixture: Fixture) -> Row:
    row = await _run(
        fixture, "scalar", "independent_loads", extmem_buffer=True
    )
    _check(
        row,
        **_external_traffic(_read_latency(fixture)),
        external_read_bytes=128,
        lsu_queue_full=POSITIVE,
    )
    return row


# Dependent loads expose all external latency
async def external_pointer_chase(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "pointer_chase", extmem_buffer=True)
    _check(
        row,
        **_external_traffic(_read_latency(fixture)),
        external_read_bytes=128,
    )
    occupancy = row["external_occupancy"]
    assert row["no_dispatch_external"] == row["external_busy"] == occupancy, row
    return row


async def external_stores(fixture: Fixture) -> Row:
    row = await _run(
        fixture, "scalar", "independent_stores", extmem_buffer=True
    )
    _check(
        row,
        **_external_traffic(_write_latency(fixture)),
        external_write_bytes=128,
        lsu_queue_full=POSITIVE,
    )
    await _expect_words(fixture, EXTMEM_BASE, 8, 42)
    return row


async def external_partial_stores(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "partial_stores", extmem_buffer=True)
    _check(
        row,
        **_external_traffic(_write_latency(fixture)),
        external_write_bytes=64,
        lsu_queue_full=POSITIVE,
    )
    return row


async def external_vector_loads(fixture: Fixture) -> Row:
    row = await _run(fixture, "vector", "vector_loads", extmem_buffer=True)
    _check(
        row,
        **_external_traffic(_read_latency(fixture)),
        external_read_bytes=512,
        lsu_queue_full=POSITIVE,
    )
    return row


async def external_vme_tile_loads(fixture: Fixture) -> Row:
    row = await _run(fixture, "vme", "vme_tile_loads", extmem_buffer=True)
    _check(
        row,
        **_external_traffic(_read_latency(fixture)),
        external_read_bytes=512,
        lsu_queue_full=POSITIVE,
        vme_busy=POSITIVE,
    )
    return row


# Kernel loads DTCM while DMA copies the external buffer into DTCM, DMA writes bypass the LSU
async def dma_copy(fixture: Fixture) -> Row:
    row = await _run(fixture, "dma", "dma_copy", extmem_buffer=True)
    _check(
        row,
        **DMA_TRAFFIC,
        bus_wait=AtLeast(KERNEL_TRANSFERS + 2),
        dtcm_read_bytes=128,
    )
    await _expect_dma_copy(fixture)
    return row


# DMA reads from external memory delay LSU requests further
async def dma_external(fixture: Fixture) -> Row:
    row = await _run(fixture, "dma", "dma_external", extmem_buffer=True)
    occupancy = KERNEL_TRANSFERS * _read_latency(fixture)
    _check(
        row,
        **DMA_TRAFFIC,
        bus_wait=POSITIVE,
        external_read_bytes=128,
        external_transfers=KERNEL_TRANSFERS,
        external_occupancy=AtLeast(occupancy + 1),
        external_busy=POSITIVE,
        no_dispatch_external=POSITIVE,
    )
    await _expect_dma_copy(fixture)
    return row


Case: TypeAlias = Callable[[Fixture], Awaitable[Row]]
EXTERNAL_CASES: Final[tuple[Case, ...]] = (
    external_loads,
    external_pointer_chase,
    external_stores,
    external_partial_stores,
    external_vector_loads,
    external_vme_tile_loads,
)
CASES: Final[tuple[Case, ...]] = (
    no_memory,
    independent_loads,
    pointer_chase,
    independent_stores,
    partial_stores,
    vector_loads,
    vector_stores,
    vector_compute,
    vme_single,
    vme_compute,
    vme_tile_loads,
    host_conflicts,
    *EXTERNAL_CASES,
    dma_copy,
    dma_external,
)


async def _run_cases(
    fixture: Fixture, cases: tuple[Case, ...], output: str
) -> None:
    results = {case.__name__: await case(fixture) for case in cases}
    output_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if output_dir:
        Path(output_dir,
             output).write_text(json.dumps(results, indent=2) + "\n")


@coralflow_test(read_delay_cycles=8)
async def counters_test(fixture: Fixture) -> None:
    await _run_cases(fixture, CASES, "counters.json")


# Longer memory delays add one cycle of external latency per cycle of delay
@coralflow_test(read_delay_cycles=24, write_delay_cycles=16)
async def delay_test(fixture: Fixture) -> None:
    await _run_cases(fixture, EXTERNAL_CASES, "delay.json")


# Kernels run unchanged with slower TCMs, each LSU request waits for the extra DTCM latency
@coralflow_test()
async def tcm_latency_test(fixture: Fixture) -> None:
    kernels = (
        ("scalar", "no_memory", 0),
        ("scalar", "pointer_chase", KERNEL_TRANSFERS),
        ("scalar", "independent_stores", KERNEL_TRANSFERS),
        ("vector", "vector_loads", KERNEL_TRANSFERS),
        ("vector", "vector_compute", 0),
        ("vme", "vme_compute", 0),
        ("vme", "vme_tile_loads", KERNEL_TRANSFERS),
    )
    baseline = {
        kernel: await _run(fixture, group, kernel)
        for group, kernel, _ in kernels
    }
    for itcm, dtcm in TCM_LATENCIES:
        for group, kernel, transfers in kernels:
            row = await _run(
                fixture, group, kernel, tcm_latency=dtcm << 4 | itcm
            )
            context = (itcm, dtcm, kernel, row)
            assert row["instructions"] == baseline[kernel]["instructions"
                                                           ], context
            assert row["bus_wait"] == transfers * (1 + dtcm), context
            if itcm and kernel == "no_memory":
                assert row["cycles"] > baseline[kernel]["cycles"], context


if __name__ == "__main__":
    coralflow_main()
