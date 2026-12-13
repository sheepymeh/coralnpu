#include "harness.h"

// mhpmcounter3-31
constexpr unsigned kHpmCounters = 29;

// Host controls must survive startup clearing .bss
volatile uint32_t g_kernel               = UINT32_MAX;
volatile uint32_t g_buffer               = UINT32_MAX;
volatile uint32_t g_events[kHpmCounters] = {UINT32_MAX};
volatile uint64_t g_results[2 + kHpmCounters];
alignas(128) uint32_t g_scratch[128];
// Host writes here while the core runs, competing with the LSU for DTCM
alignas(16) volatile uint32_t g_host_scratch[64];

template <unsigned Address>
static void write_csr(uint32_t value) {
  asm volatile("csrw %0, %1" : : "i"(Address), "r"(value) : "memory");
}

template <unsigned Address>
static uint32_t read_csr() {
  uint32_t value;
  asm volatile("csrr %0, %1" : "=r"(value) : "i"(Address) : "memory");
  return value;
}

template <unsigned Address>
static uint64_t read_counter() {
  // All counters are frozen, RV32 halves are stable
  return uint64_t(read_csr<Address + 0x80>()) << 32 | read_csr<Address>();
}

// CSR numbers are immediates, so unroll over the counter index
template <unsigned I = 0>
static void select_events() {
  if constexpr (I < kHpmCounters) {
    write_csr<0x323 + I>(g_events[I]);
    select_events<I + 1>();
  }
}

template <unsigned I = 0>
static void clear_counters() {
  if constexpr (I < kHpmCounters) {
    write_csr<0xb03 + I>(0);
    write_csr<0xb83 + I>(0);
    clear_counters<I + 1>();
  }
}

template <unsigned I = 0>
static void read_events() {
  if constexpr (I < kHpmCounters) {
    g_results[2 + I] = read_counter<0xb03 + I>();
    read_events<I + 1>();
  }
}

int main() {
  if (g_kernel == UINT32_MAX) {
    return 1;
  }
  write_csr<0x320>(UINT32_MAX);
  uint32_t *buffer = g_buffer == UINT32_MAX ? g_scratch : reinterpret_cast<uint32_t *>(g_buffer);
  for (unsigned i = 0; i < 32; ++i) {
    buffer[i] = reinterpret_cast<uintptr_t>(&buffer[(i + 1) % 32]);
  }

  select_events();
  write_csr<0xb00>(0);
  write_csr<0xb80>(0);
  write_csr<0xb02>(0);
  write_csr<0xb82>(0);
  clear_counters();

  reinterpret_cast<void (*)(uint32_t *)>(g_kernel)(buffer);

  g_results[0] = read_counter<0xb00>();
  g_results[1] = read_counter<0xb02>();
  read_events();
  return 0;
}
