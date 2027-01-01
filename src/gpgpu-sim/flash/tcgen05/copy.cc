#include "copy.h"
#include "descriptor.h"
#include "tmem.h"
#include <cassert>
namespace flash_gpgpu_sim {
bool tcgen05_copy_addresses(uint64_t raw, tcgen05_copy_shape shape,
                            std::vector<uint32_t> &out) {
  out.clear();
  const unsigned mode = raw >> 61;
  if (((raw >> 46) & 7) != 1 || ((raw >> 52) & 0x1ff) || ((raw >> 14) & 3) ||
      ((raw >> 30) & 3) || (mode != 0 && mode != 2 && mode != 4 && mode != 6))
    return false;
  const unsigned phase = (raw >> 49) & 7;
  if (!mode && phase)
    return false;
  const unsigned start = (raw & 0x3fff) << 4;
  const unsigned lbo = ((raw >> 16) & 0x3fff) << 4;
  const unsigned sbo = ((raw >> 32) & 0x3fff) << 4;
  const unsigned swizzle = mode == 2   ? 128
                           : mode == 4 ? 64
                           : mode == 6 ? 32
                                       : 0;
  const bool four = shape == tcgen05_copy_shape::rows4_bits256;
  const bool wide = four || shape == tcgen05_copy_shape::rows128_bits256 ||
                    shape == tcgen05_copy_shape::rows128_bits128;
  const unsigned words = tcgen05_copy_words(shape);
  if (wide) {
    if (start % (4 * words) ||
        (swizzle ? lbo != 16 || sbo != 8 * swizzle
                 : lbo != (four ? 64u : 2048u) || sbo != 128))
      return false;
  } else {
    // Broadcast copies still use the descriptor's eight-row stride. B200
    // repeats the first eight rows when this field is zero; it is not an
    // implicit contiguous layout. Keep the qualified zero/128B encodings.
    if (mode != 0 || lbo != 0 || (sbo != 0 && sbo != 128))
      return false;
  }
  out.reserve(tcgen05_copy_rows(shape) * words);
  for (unsigned row = 0; row < tcgen05_copy_rows(shape); ++row) {
    unsigned source_row = row;
    if (shape == tcgen05_copy_shape::warpx4)
      source_row = row % 32;
    if (shape == tcgen05_copy_shape::warpx2_02_13)
      source_row = row % 64;
    if (shape == tcgen05_copy_shape::warpx2_01_23)
      source_row = (row / 64) * 32 + row % 32;
    for (unsigned col = 0; col < words; ++col) {
      unsigned address;
      if (!wide)
        address =
            start + (source_row / 8) * sbo + (source_row % 8) * 16 + col * 4;
      else if (!swizzle)
        address = start + (row / 8) * sbo + (row % 8) * 16 + (col / 4) * lbo +
                  (col % 4) * 4;
      else {
        address = start + (row / 8) * sbo + (row % 8) * swizzle + col * 4;
        address = tcgen05_shared_swizzle(address, mode, phase);
      }
      out.push_back(address);
    }
  }
  return true;
}

bool tcgen05_copy_destination_valid(uint32_t base, tcgen05_copy_shape shape) {
  const unsigned row = base >> 16, col = base & 0xffff;
  return (shape == tcgen05_copy_shape::rows4_bits256 ? row < 32 : row == 0) &&
         col % tcgen05_copy_words(shape) == 0 &&
         col <= 512 - tcgen05_copy_words(shape);
}

bool tcgen05_copy_decompress(std::vector<uint32_t> &words, unsigned bits) {
  if ((bits != 4 && bits != 6 && bits != 8) || words.size() % 4)
    return false;
  if (bits == 8)
    return true;
  for (unsigned atom = 0; atom < words.size(); atom += 4) {
    uint32_t output[4] = {};
    for (unsigned i = 0; i < 16; ++i) {
      const unsigned bit = i * bits;
      uint32_t value = words[atom + bit / 32] >> (bit % 32);
      if (bit % 32 + bits > 32)
        value |= words[atom + bit / 32 + 1] << (32 - bit % 32);
      value &= (1u << bits) - 1;
      if (bits == 4)
        value <<= 2;
      output[i / 4] |= value << ((i % 4) * 8);
    }
    for (unsigned i = 0; i < 4; ++i)
      words[atom + i] = output[i];
  }
  return true;
}
void tcgen05_write_copy(tcgen05_tmem_manager_t &memory,
                        const tcgen05_tmem_scope_t &scope, uint32_t base,
                        tcgen05_copy_shape shape,
                        const std::vector<uint32_t> &words) {
  const unsigned width = tcgen05_copy_words(shape);
  assert(words.size() == tcgen05_copy_rows(shape) * width);
  if (shape != tcgen05_copy_shape::rows4_bits256) {
    memory.write_matrix_words(scope, base, words, 128, width);
    return;
  }
  for (unsigned row = 0; row < 4; ++row)
    memory.write_words(
        scope, tcgen05_copy_row_address(base, shape, row),
        std::vector<uint32_t>(words.begin() + row * width,
                              words.begin() + (row + 1) * width));
}
} // namespace flash_gpgpu_sim
