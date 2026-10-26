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
)
HPM_COUNTERS: Final = 29
# LSU transfers per memory kernel, DMA kernels add register accesses
KERNEL_TRANSFERS: Final = 32


@dataclass(frozen=True)
class AtLeast:
    bound: int


POSITIVE: Final = AtLeast(1)
Expected: TypeAlias = int | AtLeast
Row: TypeAlias = dict[str, int]
Fixture: TypeAlias = VerilatorTestFixture
# Events a case does not name, every window stalls dispatch at its fences
DEFAULT_EXPECTED: Final[Mapping[str, Expected]] = {"no_dispatch": POSITIVE}

# Core-local requests
LOCAL_TRAFFIC: Final[Mapping[str, Expected]] = {
    "lsu_requests": KERNEL_TRANSFERS,
    "lsu_busy_no_dispatch": POSITIVE,
}


async def _run(
    fixture: Fixture,
    group: str,
    kernel: str,
    host_writes: bool = False,
) -> Row:
    """Run kernel from group's ELF, return counters by event name"""
    path = f"coralnpu_hw/tests/cocotb/hpm_events/{group}.elf"
    elf = runfiles.Create().Rlocation(path)
    symbols = [
        "g_kernel",
        "g_events",
        "g_results",
        "g_scratch",
        "g_host_scratch",
        kernel,
    ]
    await fixture.load_elf_and_lookup_symbols(elf, symbols, optional=False)
    await fixture.write_ptr("g_kernel", kernel)
    events = np.zeros(HPM_COUNTERS, dtype=np.uint32)
    events[:len(EVENTS)] = np.arange(1, len(EVENTS) + 1)
    await fixture.write("g_events", events)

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
    # Stall attribution nests
    assert (
        row["lsu_busy_no_dispatch"] <= row["no_dispatch"] <= row["cycles"]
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


async def host_conflicts(fixture: Fixture) -> Row:
    row = await _run(fixture, "scalar", "independent_loads", host_writes=True)
    _check(
        row,
        lsu_requests=KERNEL_TRANSFERS,
        lsu_busy_no_dispatch=POSITIVE,
        dtcm_read_bytes=128,
        dtcm_conflicts=POSITIVE,
        lsu_queue_full=POSITIVE,
    )
    return row


Case: TypeAlias = Callable[[Fixture], Awaitable[Row]]
CASES: Final[tuple[Case, ...]] = (
    no_memory,
    independent_loads,
    pointer_chase,
    independent_stores,
    partial_stores,
    vector_loads,
    vector_stores,
    host_conflicts,
)


async def _run_cases(
    fixture: Fixture, cases: tuple[Case, ...], output: str
) -> None:
    results = {case.__name__: await case(fixture) for case in cases}
    output_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if output_dir:
        Path(output_dir,
             output).write_text(json.dumps(results, indent=2) + "\n")


@coralflow_test
async def counters_test(fixture: Fixture) -> None:
    await _run_cases(fixture, CASES, "counters.json")


if __name__ == "__main__":
    coralflow_main()
