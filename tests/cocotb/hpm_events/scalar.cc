#include "harness.h"

KERNEL(independent_loads) {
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

KERNEL(pointer_chase) {
  asm volatile("mv t3, %0\n" WINDOW_BEGIN
               ".rept 32\n"
               "lw t3, 0(t3)\n"
               ".endr\n" WINDOW_END
               :
               : "r"(buffer)
               : "t3", "t6", "memory");
}

KERNEL(independent_stores) {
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
KERNEL(partial_stores) {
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

KERNEL(no_memory) {
  asm volatile(WINDOW_BEGIN
               ".rept 32\n"
               "nop\n"
               ".endr\n" WINDOW_END
               :
               :
               : "t6", "memory");
}
