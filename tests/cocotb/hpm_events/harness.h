#ifndef TESTS_COCOTB_HPM_EVENTS_HARNESS_H_
#define TESTS_COCOTB_HPM_EVENTS_HARNESS_H_

#include <stdint.h>

// The host writes a kernel's address to g_kernel, so no code references kernels and they must be
// retained through --gc-sections
#define KERNEL(name) \
  extern "C" __attribute__((used, retain)) void name([[maybe_unused]] uint32_t *buffer)

// DTCM buffer for kernels without host-provided memory, enough for 32 tile slices
extern uint32_t g_scratch[128];

// Include drain time, exclude setup and result stores from counted events
#define WINDOW_BEGIN           \
  "li t6, -1\n"                \
  "fence rw, rw\n"             \
  "csrw mcountinhibit, zero\n" \
  "csrr zero, mcountinhibit\n"
#define WINDOW_END           \
  "fence rw, rw\n"           \
  "csrw mcountinhibit, t6\n" \
  "csrr zero, mcountinhibit\n"

#endif  // TESTS_COCOTB_HPM_EVENTS_HARNESS_H_
