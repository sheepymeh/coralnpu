// Zvt (Vector Matrix Extension v0.4) instruction words for the CoralNPU VME. No assembler
// supports Zvt yet, so matrix instructions are emitted with .word and fixed registers
#ifndef SW_OPT_VME_ZVT_H_
#define SW_OPT_VME_ZVT_H_

#include <cstdint>

namespace coralnpu_v2::opt::vme::zvt {

constexpr uint32_t kOpV  = 0x57;
constexpr uint32_t kOpVe = 0x77;

constexpr uint32_t Encode(uint32_t funct6, uint32_t vs2, uint32_t rs1, uint32_t funct3, uint32_t rd,
                          uint32_t opcode) {
  return funct6 << 26 | 1u << 25 | vs2 << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode;
}

// mtwiden 1, 2 and 3 select TWIDEN 1, 2 and 4
constexpr uint32_t Mtype(uint32_t tm, uint32_t tk, uint32_t mtwiden) {
  return tm << 10 | tk << 5 | mtwiden;
}

// int8 operands accumulating into int32 tiles, 16x16x4 per instruction
constexpr uint32_t kMtypeInt8 = Mtype(16, 4, 3);
// int32 tile view for moving tile rows to vectors
constexpr uint32_t kMtypeInt32 = Mtype(16, 1, 1);

// SEW 8 with altfmt (bit 8), which makes the B operand of vtmms signed
constexpr uint32_t kVtypeE8Altfmt = 0x1c0;
constexpr uint32_t kVtypeE32M4    = 0x0d2;

// int32 tile holding rows [16 * row_group, +16) and columns [16 * col_group, +16) of a 32x32 block
constexpr uint32_t Tile(int row_group, int col_group) { return row_group * 8 + col_group * 4; }

// Tile slice selector of row `row` of int32 tile `tile`
constexpr uint32_t RowSelector(uint32_t tile, uint32_t row) { return tile << 27 | row; }

// tile[mt] += A[vs2] x B[vs1] with int8 A and, under altfmt, int8 B. int32 tiles are 0, 4, 8, 12.
// Operand group v reads v, v+2, v+4, v+6 (one register per k), so v % 8 must be 0 or 1
constexpr uint32_t Vtmms(uint32_t tile, uint32_t vs2, uint32_t vs1) {
  return Encode(0x3c, vs2, vs1, 0, tile << 1 | 1, kOpVe);
}

constexpr uint32_t Vtzero(uint32_t tile) { return Encode(0x10, 30, 0, 6, tile << 1, kOpV); }

// msetmtype (tm from mtype) and msettn 16, which also sets vl = 16. Any vsetvl clears mtype, so
// run this again after RVV code
inline void Configure(uint32_t mtype, uint32_t vtype) {
  asm volatile(
      ".insn r 0x57, 7, 0x42, x0, %0, %1\n"
      ".insn r 0x57, 7, 0x44, x0, %2, x0\n"
      :
      : "r"(mtype), "r"(vtype), "r"(16)
      : "vl", "vtype", "memory");
}

}  // namespace coralnpu_v2::opt::vme::zvt

#endif  // SW_OPT_VME_ZVT_H_
