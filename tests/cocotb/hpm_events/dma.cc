#include "harness.h"

constexpr unsigned kDmaCopyBytes = 4096;  // Long enough to overlap every LSU request
alignas(16) uint8_t g_dma_dst[kDmaCopyBytes];

static volatile uint32_t &dma(uint32_t offset) {
  return *reinterpret_cast<volatile uint32_t *>(0x00032000 + offset);
}

// DMA copies buffer into DTCM while the core loads from load_base
static void dma_run(uint32_t *buffer, uint32_t *load_base) {
  dma(0x00) = 1;  // CTRL enable
  dma(0x20) = reinterpret_cast<uintptr_t>(buffer);
  dma(0x24) = reinterpret_cast<uintptr_t>(g_dma_dst);
  dma(0x28) = 0;  // Source stride
  dma(0x2c) = 0;  // Destination stride
  dma(0x30) = kDmaCopyBytes;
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

KERNEL(dma_copy) { dma_run(buffer, g_scratch); }

KERNEL(dma_external) { dma_run(buffer, buffer); }
