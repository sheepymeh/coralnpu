#include "harness.h"

// Assemblers do not support Zvt yet. int32 tile t is encoded as rd = 2 * t, plus 1 for vtmms
#define VTZERO(rd) ".insn r 0x57, 6, 0x21, x" #rd ", x0, x30\n"  // vtzero.t mt[rd / 2]
#define VTMMS(rd)  ".insn r 0x77, 0, 0x79, x" #rd ", x0, x8\n"   // vtmms    mt[rd / 2], v8, v0

// 16x16x4 int8 multiplies accumulating into int32 tiles
static inline void configure() {
  asm volatile(
      ".insn r 0x57, 7, 0x42, x0, %0, %1\n"  // msetmtype x0, %0, %1
      ".insn r 0x57, 7, 0x44, x0, %2, x0\n"  // msettn    x0, %2
      :
      : "r"(16 << 10 | 4 << 5 | 3), "r"(0x1c0), "r"(16)
      : "vl", "vtype", "memory");
}

// Tile multiplies drain slower than dispatch, filling the VME reservation station
KERNEL(vme_compute) {
  configure();
  asm volatile(VTZERO(0) VTZERO(8) VTZERO(16) VTZERO(24) WINDOW_BEGIN ".rept 8\n" VTMMS(1) VTMMS(9)
                   VTMMS(17) VTMMS(25) ".endr\n" WINDOW_END
               :
               :
               : "t6", "memory");
}

// vtle8 loads one 16-byte tile slice, through the LSU queue like other loads
KERNEL(vme_tile_loads) {
  configure();
  asm volatile("mv t3, %0\n" WINDOW_BEGIN
               ".rept 32\n"
               ".insn r 0b0000111, 0b111, 0b0001001, zero, t3, zero\n"
               "addi t3, t3, 16\n"
               ".endr\n" WINDOW_END
               :
               : "r"(buffer)
               : "t3", "t6", "memory");
}

KERNEL(vme_single) {
  configure();
  asm volatile(VTZERO(0) WINDOW_BEGIN VTMMS(1) WINDOW_END : : : "t6", "memory");
}
