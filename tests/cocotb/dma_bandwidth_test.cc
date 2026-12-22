#include <cstdint>

// Times one DMA copy per direction, the testbench fills extmem_src and checks the copies

constexpr uint32_t kDmaBase     = 0x00032000;
constexpr uint32_t kBufferBytes = 4096;

struct Results {
  uint32_t status;
  uint32_t cycles;
};

alignas(16) uint8_t extmem_src[kBufferBytes] __attribute__((section(".extdata")));
alignas(16) uint8_t dtcm_copy[kBufferBytes];
alignas(16) uint8_t extmem_from_dtcm[kBufferBytes] __attribute__((section(".extdata")));
alignas(16) uint8_t extmem_from_extmem[kBufferBytes] __attribute__((section(".extdata")));
volatile Results results[3] __attribute__((section(".data"))) = {};

static volatile uint32_t &dma(uint32_t offset) {
  return *reinterpret_cast<volatile uint32_t *>(kDmaBase + offset);
}

static uint32_t mcycle() {
  uint32_t cycles;
  asm volatile("csrr %0, mcycle" : "=r"(cycles));
  return cycles;
}

static void copy(volatile Results &result, const uint8_t *src, uint8_t *dst) {
  dma(0x20) = reinterpret_cast<uintptr_t>(src);
  dma(0x24) = reinterpret_cast<uintptr_t>(dst);
  dma(0x28) = 0;  // Source stride
  dma(0x2c) = 0;  // Destination stride
  dma(0x30) = kBufferBytes;
  dma(0x34) = 1;  // Rows
  dma(0x38) = 0;  // Plane stride

  const uint32_t start = mcycle();
  dma(0x3c)            = 0;  // CFG copy, submits the descriptor
  uint32_t status;
  do {
    status = dma(0x04);
  } while ((status & 0x6) == 0);  // STATUS done or error
  result.cycles = mcycle() - start;
  result.status = status;
}

int main() {
  dma(0x00) = 1;  // CTRL enable
  copy(results[0], extmem_src, dtcm_copy);
  copy(results[1], dtcm_copy, extmem_from_dtcm);
  copy(results[2], extmem_src, extmem_from_extmem);
  return 0;
}
