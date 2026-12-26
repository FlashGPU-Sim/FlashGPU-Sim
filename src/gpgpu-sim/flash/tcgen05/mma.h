#ifndef FLASH_GPGPU_SIM_TCGEN05_MMA_H
#define FLASH_GPGPU_SIM_TCGEN05_MMA_H

#include "descriptor.h"

#include <cstdint>
#include <vector>

namespace flash_gpgpu_sim {

float tcgen05_f16_to_f32(uint16_t f16);
float tcgen05_bf16_to_f32(uint16_t bf16);
uint16_t tcgen05_f32_to_f16(float f32);
uint32_t tcgen05_f32_to_bits(float value);
float tcgen05_bits_to_f32(uint32_t value);

std::vector<uint32_t> tcgen05_mma_f16_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint16_t> &a,
    const std::vector<uint16_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d);

// Decode one narrow float element.  format is an f8f6f4 atype/btype
// field; bits holds the element in its low bits (4, 6 or 8 wide).
float tcgen05_narrow_to_f32(uint8_t format, uint32_t bits);

// Decode one block scale factor: UE8M0 (power of two, 0xff is NaN)
// or UE4M3 (unsigned E4M3, 0x7f is NaN).
float tcgen05_scale_to_f32(uint8_t scale_format, uint8_t bits);

// Dense .kind::f8f6f4 compute.  a/b hold one element per entry in
// their low bits, row-major logical order (A is m x k, or k x m when
// transpose_a; B is k x n, or n x k when transpose_b).
std::vector<uint32_t> tcgen05_mma_f8f6f4_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint32_t> &a,
    const std::vector<uint32_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d);

// Dense .kind::i8 compute into s32 D.  a/b hold one byte per entry.
// With saturate set, the result clamps to the s32 range instead of
// wrapping.
std::vector<uint32_t> tcgen05_mma_i8_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint32_t> &a,
    const std::vector<uint32_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d);

// Block-scaled compute (.kind::mxf8f6f4/.kind::mxf4/.kind::mxf4nvf4):
// D = (A * scale_a) @ (B * scale_b) + D, where scale_a is m x
// scale_vec and scale_b is scale_vec x n, both row-major raw bytes,
// and the K extent splits into scale_vec equal chunks (scale_vec is
// the effective count: 1/2/4, or 3/6 for .block32/.block16 at
// K=96).  a/b element encoding follows the kind (f8f6f4 formats,
// or E2M1 for mxf4 kinds).
std::vector<uint32_t> tcgen05_mma_block_scaled_compute_words(
    const tcgen05_mma_descriptor_t &desc, uint32_t scale_vec,
    const std::vector<uint32_t> &a, const std::vector<uint32_t> &b,
    const std::vector<uint8_t> &scale_a, const std::vector<uint8_t> &scale_b,
    const std::vector<uint32_t> &input_d, bool enable_input_d);

// Unpack a narrow A operand read from TMEM words (rows x
// word_columns, row-major, one TMEM lane per row as in the f16 A
// model) into m x k element entries.  Packing along K: mxf4 kinds
// pack two E2M1 elements per byte, low nibble first (K=64 -> 8
// words, K=96 -> 12 words); f8f6f4/i8/mxf8f6f4 use one byte
// container per element, element in the low bits (K=32 -> 8 words).
// A in TMEM is K-major only; transpose_a must be clear.
std::vector<uint32_t> tcgen05_unpack_tmem_narrow_words(
    const tcgen05_mma_descriptor_t &desc,
    const std::vector<uint32_t> &words, uint32_t word_columns);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_MMA_H
