#ifndef FLASH_GPGPU_SIM_TCGEN05_MMA_H
#define FLASH_GPGPU_SIM_TCGEN05_MMA_H

#include "descriptor.h"

#include <cstdint>
#include <vector>

namespace flash_gpgpu_sim {

float tcgen05_f16_to_f32(uint16_t f16);
float tcgen05_bf16_to_f32(uint16_t bf16);
// Round-to-nearest-even f32 -> f16 (subnormals and overflow to inf
// included), matching the accumulator conversion of a .kind::f16 MMA
// with f16 D.
uint16_t tcgen05_f32_to_f16(float f32);
uint32_t tcgen05_f32_to_bits(float value);
float tcgen05_bits_to_f32(uint32_t value);
// TF32 operand value: an f32 bit pattern with the low 13 mantissa bits
// dropped, as stored in shared/Tensor Memory.
float tcgen05_tf32_to_f32(uint32_t tf32_bits);

// Expand a packed sparse A (m x k/2, row-major logical order) into the
// dense m x k matrix using the per-row sparsity-metadata indices
// (m x 8 4-bit indices, row-major). Transpose/negate are applied by the
// compute step, not here.
std::vector<uint16_t>
tcgen05_expand_sparse_a_f16(const tcgen05_mma_descriptor_t &desc,
                            const std::vector<uint16_t> &packed_a,
                            const std::vector<uint32_t> &meta_indices);
std::vector<uint32_t>
tcgen05_expand_sparse_a_tf32(const tcgen05_mma_descriptor_t &desc,
                             const std::vector<uint32_t> &packed_a,
                             const std::vector<uint32_t> &meta_indices);
// Narrow/block-scaled sparse A (f8f6f4/i8/mxf8f6f4 2:4, mxf4/
// mxf4nvf4 4:8 in pairs): packed m x k/2 elements (one per entry,
// low bits) plus m x 16 metadata indices -> dense m x k.  desc.m
// is the row count of the (half) tile being expanded.
std::vector<uint32_t>
tcgen05_expand_sparse_a_narrow(const tcgen05_mma_descriptor_t &desc,
                               const std::vector<uint32_t> &packed_a,
                               const std::vector<uint32_t> &meta_indices);

// Dense compute. `a` is m x k and `b` is k x n in logical row-major
// order (the transpose descriptor bits reinterpret the storage order,
// as before). input_d / output are m x n TMEM words: f32 bit patterns,
// or f16 values in the low half when desc.d_type == 0 (kind::f16 and
// kind::f8f6f4).
// scale_input_d is the PTX scale-input-d immediate: the accumulator
// input is multiplied by 2^-scale_input_d (0..15) before accumulation.
std::vector<uint32_t> tcgen05_mma_f16_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint16_t> &a,
    const std::vector<uint16_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d, uint32_t scale_input_d = 0);
std::vector<uint32_t> tcgen05_mma_tf32_compute_words(
    const tcgen05_mma_descriptor_t &desc, const std::vector<uint32_t> &a,
    const std::vector<uint32_t> &b, const std::vector<uint32_t> &input_d,
    bool enable_input_d, uint32_t scale_input_d = 0);

// Decode one narrow float element.  format is an f8f6f4 atype/btype
// field; bits holds the element in its low bits (4, 6 or 8 wide).
float tcgen05_narrow_to_f32(uint8_t format, uint32_t bits);

// Decode one block scale factor: UE8M0 (power of two, 0xff is NaN)
// or UE4M3 (unsigned E4M3, 0x7f is NaN).
float tcgen05_scale_to_f32(uint8_t scale_format, uint8_t bits);

// Dense .kind::f8f6f4 compute (also the expanded-sparse path: desc.k
// is the logical K).  a/b hold one element per entry in their low
// bits, row-major logical order (A is m x k, or k x m when
// transpose_a; B is k x n, or n x k when transpose_b).  D is f16
// when desc.d_type == 0, else f32; no scale-input-d (PTX allows it
// only for kind::f16/tf32).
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
// and the logical K extent splits into scale_vec equal chunks (for
// sparse, A is the expanded dense matrix and desc.k the doubled
// logical K, so each scale covers twice as many logical K elements
// as in the dense form; scale_vec itself does not double).  a/b
// element encoding follows the kind (f8f6f4 formats, or E2M1).
std::vector<uint32_t> tcgen05_mma_block_scaled_compute_words(
    const tcgen05_mma_descriptor_t &desc, uint32_t scale_vec,
    const std::vector<uint32_t> &a, const std::vector<uint32_t> &b,
    const std::vector<uint8_t> &scale_a, const std::vector<uint8_t> &scale_b,
    const std::vector<uint32_t> &input_d, bool enable_input_d);

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_MMA_H
