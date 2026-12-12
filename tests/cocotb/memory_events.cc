#include <stdint.h>

enum Kernel {
  kIndependentLoads,
  kPointerChase,
  kIndependentStores,
  kVectorLoads,
  kVectorStores,
  kNoMemory,
  kPartialStores,
  kVectorCompute,
  kDmaCopy,
  kDmaExternal,
};

// mhpmcounter3-31
constexpr unsigned kMaxEvents = 29;
constexpr unsigned kDmaBytes  = 4096;  // Long enough to overlap every LSU request

// Host controls must survive startup clearing .bss
volatile uint32_t g_kernel             = UINT32_MAX;
volatile uint32_t g_buffer             = UINT32_MAX;
volatile uint32_t g_events[kMaxEvents] = {UINT32_MAX};
volatile uint64_t g_results[2 + kMaxEvents];
alignas(128) uint32_t g_scratch[32];
alignas(16) uint8_t g_dma_dst[kDmaBytes];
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
  if constexpr (I < kMaxEvents) {
    write_csr<0x323 + I>(g_events[I]);
    select_events<I + 1>();
  }
}

template <unsigned I = 0>
static void clear_counters() {
  if constexpr (I < kMaxEvents) {
    write_csr<0xb03 + I>(0);
    write_csr<0xb83 + I>(0);
    clear_counters<I + 1>();
  }
}

template <unsigned I = 0>
static void read_events() {
  if constexpr (I < kMaxEvents) {
    g_results[2 + I] = read_counter<0xb03 + I>();
    read_events<I + 1>();
  }
}

// Include drain time, exclude setup and result stores from memory events
#define WINDOW_BEGIN           \
  "li t6, -1\n"                \
  "fence rw, rw\n"             \
  "csrw mcountinhibit, zero\n" \
  "csrr zero, mcountinhibit\n"
#define WINDOW_END           \
  "fence rw, rw\n"           \
  "csrw mcountinhibit, t6\n" \
  "csrr zero, mcountinhibit\n"

static void independent_loads(uint32_t *buffer) {
  asm volatile("mv t3, %0\n" WINDOW_BEGIN
               ".rept 4\n"
               "lw t0, 0(t3)\n"
               "lw t1, 4(t3)\n"
               "lw t2, 8(t3)\n"
               "lw t4, 12(t3)\n"
               "lw t5, 16(t3)\n"
               "lw a0, 20(t3)\n"
               "lw a1, 24(t3)\n"
               "lw a2, 28(t3)\n"
               ".endr\n" WINDOW_END
               :
               : "r"(buffer)
               : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "memory");
}

static void pointer_chase(uint32_t *buffer) {
  asm volatile("mv t3, %0\n" WINDOW_BEGIN
               ".rept 32\n"
               "lw t3, 0(t3)\n"
               ".endr\n" WINDOW_END
               :
               : "r"(buffer)
               : "t3", "t6", "memory");
}

static void independent_stores(uint32_t *buffer) {
  asm volatile(
      "mv t3, %0\n"
      "li t0, 42\n" WINDOW_BEGIN
      ".rept 4\n"
      "sw t0, 0(t3)\n"
      "sw t0, 4(t3)\n"
      "sw t0, 8(t3)\n"
      "sw t0, 12(t3)\n"
      "sw t0, 16(t3)\n"
      "sw t0, 20(t3)\n"
      "sw t0, 24(t3)\n"
      "sw t0, 28(t3)\n"
      ".endr\n" WINDOW_END
      :
      : "r"(buffer)
      : "t0", "t3", "t6", "memory");
}

// 1 + 2 + 4 + 1 enabled bytes per group
static void partial_stores(uint32_t *buffer) {
  asm volatile(
      "mv t3, %0\n"
      "li t0, 42\n" WINDOW_BEGIN
      ".rept 8\n"
      "sb t0, 0(t3)\n"
      "sh t0, 2(t3)\n"
      "sw t0, 4(t3)\n"
      "sb t0, 9(t3)\n"
      ".endr\n" WINDOW_END
      :
      : "r"(buffer)
      : "t0", "t3", "t6", "memory");
}

#define VECTOR_SETUP                    \
  "vsetivli zero, 4, e32, m1, ta, ma\n" \
  "mv a0, %0\n"                         \
  "addi a1, a0, 16\n"                   \
  "addi a2, a0, 32\n"                   \
  "addi a3, a0, 48\n"                   \
  "addi a4, a0, 64\n"                   \
  "addi a5, a0, 80\n"                   \
  "addi a6, a0, 96\n"                   \
  "addi a7, a0, 112\n"

static void vector_loads(uint32_t *buffer) {
  asm volatile(VECTOR_SETUP WINDOW_BEGIN
               ".rept 4\n"
               "vle32.v v8, (a0)\n"
               "vle32.v v9, (a1)\n"
               "vle32.v v10, (a2)\n"
               "vle32.v v11, (a3)\n"
               "vle32.v v12, (a4)\n"
               "vle32.v v13, (a5)\n"
               "vle32.v v14, (a6)\n"
               "vle32.v v15, (a7)\n"
               ".endr\n" WINDOW_END
               :
               : "r"(buffer)
               : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "t6", "v8", "v9", "v10", "v11",
                 "v12", "v13", "v14", "v15", "memory");
}

static void vector_stores(uint32_t *buffer) {
  asm volatile(VECTOR_SETUP "vmv.v.i v8, 7\n" WINDOW_BEGIN
                            ".rept 4\n"
                            "vse32.v v8, (a0)\n"
                            "vse32.v v8, (a1)\n"
                            "vse32.v v8, (a2)\n"
                            "vse32.v v8, (a3)\n"
                            "vse32.v v8, (a4)\n"
                            "vse32.v v8, (a5)\n"
                            "vse32.v v8, (a6)\n"
                            "vse32.v v8, (a7)\n"
                            ".endr\n" WINDOW_END
               :
               : "r"(buffer)
               : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "t6", "v8", "memory");
}

// Divides drain slower than dispatch, filling the RVV queue without memory traffic
static void vector_compute() {
  asm volatile(
      "vsetvli t0, zero, e32, m8, ta, ma\n"
      "vmv.v.i v8, 7\n"
      "vmv.v.i v16, 3\n" WINDOW_BEGIN
      ".rept 32\n"
      "vdivu.vv v24, v8, v16\n"
      ".endr\n" WINDOW_END
      :
      :
      : "t0", "t6", "v8", "v16", "v24", "memory");
}

static void no_memory() {
  asm volatile(WINDOW_BEGIN
               ".rept 32\n"
               "nop\n"
               ".endr\n" WINDOW_END
               :
               :
               : "t6", "memory");
}

static volatile uint32_t &dma(uint32_t offset) {
  return *reinterpret_cast<volatile uint32_t *>(0x00032000 + offset);
}

// DMA copies buffer into DTCM while the core loads from load_base
static void dma_copy(uint32_t *buffer, uint32_t *load_base) {
  dma(0x00) = 1;  // CTRL enable
  dma(0x20) = reinterpret_cast<uintptr_t>(buffer);
  dma(0x24) = reinterpret_cast<uintptr_t>(g_dma_dst);
  dma(0x28) = 0;  // Source stride
  dma(0x2c) = 0;  // Destination stride
  dma(0x30) = kDmaBytes;
  dma(0x34) = 1;  // Rows
  asm volatile(WINDOW_BEGIN ::: "t6", "memory");
  dma(0x3c) = 0;  // CFG copy, submits the descriptor
  asm volatile(
      ".rept 32\n"
      "lw t0, 0(%0)\n"
      ".endr\n"
      :
      : "r"(load_base)
      : "t0", "memory");
  while ((dma(0x04) & 0x6) == 0) {  // STATUS done or error
  }
  asm volatile(WINDOW_END ::: "t6", "memory");
}

int main() {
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

  switch (g_kernel) {
    case kIndependentLoads:
      independent_loads(buffer);
      break;
    case kPointerChase:
      pointer_chase(buffer);
      break;
    case kIndependentStores:
      independent_stores(buffer);
      break;
    case kVectorLoads:
      vector_loads(buffer);
      break;
    case kVectorStores:
      vector_stores(buffer);
      break;
    case kNoMemory:
      no_memory();
      break;
    case kPartialStores:
      partial_stores(buffer);
      break;
    case kVectorCompute:
      vector_compute();
      break;
    case kDmaCopy:
      dma_copy(buffer, g_scratch);
      break;
    case kDmaExternal:
      dma_copy(buffer, buffer);
      break;
    default:
      return 1;
  }

  g_results[0] = read_counter<0xb00>();
  g_results[1] = read_counter<0xb02>();
  read_events();
  return 0;
}
