#include "harness.h"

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

KERNEL(vector_loads) {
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

KERNEL(vector_stores) {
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
KERNEL(vector_compute) {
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
