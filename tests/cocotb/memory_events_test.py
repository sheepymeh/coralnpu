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
)
MAX_EVENTS = 29
TRANSFERS = 32


@dataclasses.dataclass(frozen=True)
class Case:
    name: str
    kernel: int
    read_bytes: int = 0
    write_bytes: int = 0
    dependent: bool = False  # each load waits for the previous one


CASES = (
    Case("no_memory", 5),
    Case("independent_loads", 0, read_bytes=128),
    Case("pointer_chase", 1, read_bytes=128, dependent=True),
    Case("independent_stores", 2, write_bytes=128),
    Case("vector_loads", 3, read_bytes=512),
    Case("vector_stores", 4, write_bytes=512),
)


async def _run_case(fixture, case):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/tests/cocotb/memory_events.elf")
    await fixture.load_elf_and_lookup_symbols(
        elf,
        [
            "g_kernel",
            "g_events",
            "g_results",
            "g_scratch",
        ],
    )
    await fixture.write_word("g_kernel", case.kernel)
    events = np.zeros(MAX_EVENTS, dtype=np.uint32)
    events[:len(EVENTS)] = np.arange(1, len(EVENTS) + 1)
    await fixture.write("g_events", events)

    await fixture.run_to_halt(timeout_cycles=50000)

    values = await fixture.read(
        "g_results", dtype=np.uint64, shape=(2 + MAX_EVENTS, )
    )
    names = ("cycles", "instructions") + EVENTS
    row = dict(zip(names, (int(value) for value in values)))

    if case.kernel in (2, 4):  # Stores of known values
        size, value = (32, 42) if case.kernel == 2 else (128, 7)
        words = await fixture.read(
            "g_scratch", dtype=np.uint32, shape=(size // 4, )
        )
        assert np.all(words == value), (case.name, words)
    return row


def _check(case, row):

    def expect(event, value):
        assert row[event] == value, (case.name, event, row[event], value)

    def holds(condition):
        assert condition, (case.name, row)

    memory = case.read_bytes + case.write_bytes > 0
    transfers = TRANSFERS if memory else 0

    expect("lsu_requests", transfers)

    # Stall attribution nests, and only memory work can keep the LSU busy
    holds(row["lsu_busy_no_dispatch"] <= row["no_dispatch"] <= row["cycles"])
    if not memory:
        expect("lsu_busy_no_dispatch", 0)
        expect("lsu_queue_full", 0)

    # Dependent loads stall on data, never on queue space
    if case.dependent:
        expect("lsu_queue_full", 0)
    elif memory:
        holds(row["lsu_queue_full"] > 0)


async def _run_cases(fixture, cases, output):
    results = {}
    for case in cases:
        row = await _run_case(fixture, case)
        results[case.name] = row
        _check(case, row)
    output_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if output_dir:
        Path(output_dir,
             output).write_text(json.dumps(results, indent=2) + "\n")


# Run against the model built with --enableMemoryCounters.
@coralflow_test
async def memory_events_counters_test(fixture):
    await _run_cases(fixture, CASES, "memory_events.json")


if __name__ == "__main__":
    coralflow_main()
