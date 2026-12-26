#ifndef FLASH_GPGPU_SIM_TCGEN05_LDST_H
#define FLASH_GPGPU_SIM_TCGEN05_LDST_H

#include <cstdint>

namespace flash_gpgpu_sim {

enum class tcgen05_ldst_shape_t {
  k32x32b,
  k16x64b,
  k16x128b,
  k16x256b,
  k16x32bx2,
};

// Registers per lane for shape x num, or 0 for an invalid combination
// (PTX ISA tcgen05.ld/st register-count table; at most 128 registers).
inline unsigned tcgen05_ldst_registers(tcgen05_ldst_shape_t shape,
                                       unsigned num) {
  unsigned per = 0;
  switch (shape) {
    case tcgen05_ldst_shape_t::k32x32b:
    case tcgen05_ldst_shape_t::k16x64b:
    case tcgen05_ldst_shape_t::k16x32bx2:
      per = 1;
      break;
    case tcgen05_ldst_shape_t::k16x128b:
      per = 2;
      break;
    case tcgen05_ldst_shape_t::k16x256b:
      per = 4;
      break;
  }
  const unsigned regs = per * num;
  return (num != 0 && regs <= 128) ? regs : 0;
}

struct tcgen05_ldst_coord_t {
  unsigned access;  // 0, or 1 for the second .16x32bx2 access
  unsigned row;     // TMEM lane offset from the access base address
  unsigned column;  // TMEM column offset (before pack/unpack doubling)
};

// Coordinate of register `reg` held by warp lane `lane`, per the PTX
// data-movement shapes for tcgen05.ld/st.
inline tcgen05_ldst_coord_t tcgen05_ldst_coord(tcgen05_ldst_shape_t shape,
                                               unsigned lane, unsigned reg) {
  switch (shape) {
    case tcgen05_ldst_shape_t::k32x32b:
      return {0, lane, reg};
    case tcgen05_ldst_shape_t::k16x64b:
      return {0, lane / 4 + 8 * (lane % 2), (lane / 2) % 2 + 2 * reg};
    case tcgen05_ldst_shape_t::k16x128b:
      return {0, lane / 4 + 8 * (reg % 2), lane % 4 + 4 * (reg / 2)};
    case tcgen05_ldst_shape_t::k16x256b:
      return {0, lane / 4 + 8 * ((reg / 2) % 2),
              reg % 2 + 2 * (lane % 4) + 8 * (reg / 4)};
    case tcgen05_ldst_shape_t::k16x32bx2:
      return {lane / 16, lane % 16, reg};
  }
  return {0, 0, 0};
}

}  // namespace flash_gpgpu_sim

#endif
