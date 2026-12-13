#include "harness.h"
#include "sw/opt/vme/zvt.h"

// Tile multiplies drain slower than dispatch, filling the VME reservation station
KERNEL(vme_compute) {
  using namespace coralnpu_v2::opt::vme::zvt;
  Configure(kMtypeInt8, kVtypeE8Altfmt);
  asm volatile(".word %[z0]\n.word %[z1]\n.word %[z2]\n.word %[z3]\n" WINDOW_BEGIN
               ".rept 8\n"
               ".word %[m0]\n.word %[m1]\n.word %[m2]\n.word %[m3]\n"
               ".endr\n" WINDOW_END
               :
               : [z0] "i"(Vtzero(Tile(0, 0))), [z1] "i"(Vtzero(Tile(0, 1))),
                 [z2] "i"(Vtzero(Tile(1, 0))), [z3] "i"(Vtzero(Tile(1, 1))),
                 [m0] "i"(Vtmms(Tile(0, 0), 0, 8)), [m1] "i"(Vtmms(Tile(0, 1), 0, 8)),
                 [m2] "i"(Vtmms(Tile(1, 0), 0, 8)), [m3] "i"(Vtmms(Tile(1, 1), 0, 8))
               : "t6", "memory");
}

// vtle8 loads one 16-byte tile slice, through the LSU queue like other loads
KERNEL(vme_tile_loads) {
  using namespace coralnpu_v2::opt::vme::zvt;
  Configure(kMtypeInt8, kVtypeE8Altfmt);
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
  using namespace coralnpu_v2::opt::vme::zvt;
  Configure(kMtypeInt8, kVtypeE8Altfmt);
  asm volatile(".word %[z0]\n" WINDOW_BEGIN ".word %[m0]\n" WINDOW_END
               :
               : [z0] "i"(Vtzero(Tile(0, 0))), [m0] "i"(Vtmms(Tile(0, 0), 0, 8))
               : "t6", "memory");
}
