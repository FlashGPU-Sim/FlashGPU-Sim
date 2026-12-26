#pragma once
// Six Blackwell CP shapes and both padded byte-expansion forms. This helper
// only emits the instruction; each fixture owns allocation and synchronization.
template <unsigned Shape, unsigned Bits, unsigned Group>
__device__ __forceinline__ void tcgen05_test_copy(
    unsigned address, unsigned long long descriptor) {
#define COPY(G, SH, FORMAT)                             \
  asm volatile("tcgen05.cp.cta_group::" G "." SH FORMAT \
               " [%0],%1;" ::"r"(address),              \
               "l"(descriptor)                          \
               : "memory")
#define FORMAT(G, SH)                \
  if constexpr (Bits == 8) {         \
    COPY(G, SH, "");                 \
  } else if constexpr (Bits == 6) {  \
    COPY(G, SH, ".b8x16.b6x16_p32"); \
  } else {                           \
    COPY(G, SH, ".b8x16.b4x16_p64"); \
  }
#define SHAPES(G)                       \
  if constexpr (Shape == 0) {           \
    FORMAT(G, "128x256b");              \
  } else if constexpr (Shape == 1) {    \
    FORMAT(G, "128x128b");              \
  } else if constexpr (Shape == 2) {    \
    FORMAT(G, "4x256b");                \
  } else if constexpr (Shape == 3) {    \
    FORMAT(G, "64x128b.warpx2::02_13"); \
  } else if constexpr (Shape == 4) {    \
    FORMAT(G, "64x128b.warpx2::01_23"); \
  } else {                              \
    FORMAT(G, "32x128b.warpx4");        \
  }
  if constexpr (Group == 1) {
    SHAPES("1");
  } else {
    SHAPES("2");
  }
#undef SHAPES
#undef FORMAT
#undef COPY
}
