#pragma once
#include <cstdint>
#include <vector>
namespace flash_gpgpu_sim {
class tcgen05_tmem_manager_t;
struct tcgen05_tmem_scope_t;
enum class tcgen05_copy_shape {
  rows128_bits256,
  rows128_bits128,
  warpx2_02_13,
  warpx2_01_23,
  warpx4,
  rows4_bits256
};
inline unsigned tcgen05_copy_rows(tcgen05_copy_shape shape) {
  return shape == tcgen05_copy_shape::rows4_bits256 ? 4 : 128;
}
inline unsigned tcgen05_copy_words(tcgen05_copy_shape shape) {
  return shape == tcgen05_copy_shape::rows4_bits256 ||
                 shape == tcgen05_copy_shape::rows128_bits256
             ? 8
             : 4;
}
// Four-row copies write the same lane offset in each 32-row partition.
inline uint32_t tcgen05_copy_row_address(uint32_t base,
                                         tcgen05_copy_shape shape,
                                         unsigned row) {
  return base +
         ((shape == tcgen05_copy_shape::rows4_bits256 ? row * 32 : row) << 16);
}
bool tcgen05_copy_destination_valid(uint32_t base, tcgen05_copy_shape shape);
// Each padded 16-byte atom produces sixteen byte containers. FP4 occupies
// bits5:2; FP6 occupies bits5:0. This is bit expansion, not FP8 conversion.
bool tcgen05_copy_decompress(std::vector<uint32_t> &words,
                             unsigned source_bits);
void tcgen05_write_copy(tcgen05_tmem_manager_t &memory,
                        const tcgen05_tmem_scope_t &scope, uint32_t base,
                        tcgen05_copy_shape shape,
                        const std::vector<uint32_t> &words);
// One address for each destination word, in datapath-major order. Both
// frontends use this layout; memory ownership and error transport stay outside.
bool tcgen05_copy_addresses(uint64_t descriptor, tcgen05_copy_shape shape,
                            std::vector<uint32_t> &addresses);
} // namespace flash_gpgpu_sim
