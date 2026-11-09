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
"""Measure independent LSU throughput separately from load dependency latency."""

import json
import logging
import os
from pathlib import Path

from bazel_tools.tools.python.runfiles import runfiles
import numpy as np

from coralnpu_test_utils.coralflow.runner import (
    coralflow_main,
    coralflow_test,
)

COUNTERS = (
    "cycles",
    "instructions",
    "dispatch_stalls",
    "bus_transfers",
    "bus_wait_cycles",
    "backlog_bus_idle_cycles",
)
CASES = (
    ("no_memory", 5, False),
    ("independent_loads", 0, False),
    ("pointer_chase", 1, False),
    ("independent_stores", 2, False),
    ("vector_loads", 3, False),
    ("vector_stores", 4, False),
    ("external_loads", 0, True),
)
READ_DELAY_CYCLES = 8


async def _run_lsu_cycle_bench(fixture, expect_memory_counters):
    r = runfiles.Create()
    elf = r.Rlocation("coralnpu_hw/tests/cocotb/lsu_cycle_bench.elf")
    results = {}
    logging.info("Benchmark LSU using performance counters")

    for name, bench_id, external in CASES:
        await fixture.load_elf_and_lookup_symbols(
            elf,
            [
                "g_selected_bench",
                "g_buffer",
                "g_memory_counters_enabled",
                "g_results",
                "g_scratch",
            ],
        )
        await fixture.write_word("g_selected_bench", bench_id)
        if external:
            await fixture.write_word("g_buffer", 0x20000000)
            await fixture.write(0x20000000, bytes(128))
        await fixture.run_to_halt(timeout_cycles=20000)
        actual_enabled = await fixture.read_word("g_memory_counters_enabled")
        assert actual_enabled == expect_memory_counters

        values = await fixture.read(
            "g_results", dtype=np.uint64, shape=(len(COUNTERS), )
        )
        row = dict(zip(COUNTERS, (int(value) for value in values)))
        results[name] = row
        logging.info(
            "%s: %s", name, ", ".join(str(value) for value in row.values())
        )
        assert row["cycles"] > 0 and row["instructions"] >= 32
        if expect_memory_counters and name != "no_memory":
            assert row["bus_transfers"] == 32, (name, row)
            if external:
                assert (row["bus_wait_cycles"] >= 32 * READ_DELAY_CYCLES), row
            else:
                # TCM responses take a few cycles, with no external latency
                assert (
                    row["bus_transfers"] <= row["bus_wait_cycles"] <=
                    4 * row["bus_transfers"]
                ), (name, row)
        else:
            assert all(row[counter] == 0 for counter in COUNTERS[2:]), row

        if name in ("independent_stores", "vector_stores"):
            size = 32 if bench_id == 2 else 128
            expected = 42 if bench_id == 2 else 7
            words = await fixture.read(
                "g_scratch", dtype=np.uint32, shape=(size // 4, )
            )
            assert np.all(words == expected), (name, words)

    output_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
    if output_dir:
        output_path = Path(output_dir, "lsu_cycle_bench.json")
        output_path.write_text(json.dumps(results, indent=2) + "\n")


# Run against the default model, which has memory counters disabled.
@coralflow_test(read_delay_cycles=READ_DELAY_CYCLES)
async def lsu_cycle_bench_test(fixture):
    await _run_lsu_cycle_bench(fixture, expect_memory_counters=False)


# Run against the model built with --enableMemoryCounters.
@coralflow_test(read_delay_cycles=READ_DELAY_CYCLES)
async def lsu_cycle_bench_counters_test(fixture):
    await _run_lsu_cycle_bench(fixture, expect_memory_counters=True)


if __name__ == "__main__":
    coralflow_main()
