#ifndef FLASH_GPGPU_SIM_TENSORMAP_H
#define FLASH_GPGPU_SIM_TENSORMAP_H

#include <cstdint>

// Forward declarations
class memory_space;
class ptx_thread_info;
class ptx_instruction;

#define TENSORMAP_DESCRIPTOR_SIZE 128u

// Element data type encoding
#define TMA_DTYPE_U8 0u
#define TMA_DTYPE_U16 1u
#define TMA_DTYPE_U32 2u
#define TMA_DTYPE_S32 3u
#define TMA_DTYPE_U64 4u
#define TMA_DTYPE_S64 5u
#define TMA_DTYPE_F16 6u
#define TMA_DTYPE_F32 7u
#define TMA_DTYPE_F64 8u
#define TMA_DTYPE_BF16 9u
#define TMA_DTYPE_F32_FTZ 10u
#define TMA_DTYPE_TF32 11u
#define TMA_DTYPE_TF32_FTZ 12u

// Interleave layout modes (in bytes)
#define TMA_INTERLEAVE_NONE 0u
#define TMA_INTERLEAVE_16B 1u
#define TMA_INTERLEAVE_32B 2u

// Swizzle modes.  Values 0-4 match the PTX tensormap.replace
// .swizzle_mode encoding.  Values 5-7 are internal encodings of the
// 128-byte swizzle atomicity sub-modes, which PTX selects through the
// separate .swizzle_atomicity field and the CUDA driver API through
// CUtensorMapSwizzle values 4-6; neither numbering is stored raw.
#define TMA_SWIZZLE_NONE 0u
#define TMA_SWIZZLE_32B 1u
#define TMA_SWIZZLE_64B 2u
#define TMA_SWIZZLE_128B 3u
#define TMA_SWIZZLE_96B 4u
#define TMA_SWIZZLE_128B_ATOM_32B 5u
#define TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B 6u
#define TMA_SWIZZLE_128B_ATOM_64B 7u

// Out-of-bound fill modes
#define TMA_OOB_ZERO 0u
#define TMA_OOB_NAN 1u

typedef union __attribute__((aligned(128))) tensormap_descriptor_t {
  // 1) Raw views
  uint8_t raw_bytes[128];
  uint64_t raw_u64[16];

  // 2) Structured view (packed to maintain exact offsets)
  struct __attribute__((packed)) {
    // Core addressing
    uint64_t globalAddress; // [0-7]

    // Shape
    uint32_t tensorRank;   // [8-11]
    uint32_t boxDim[5];    // [12-31]
    uint32_t globalDim[5]; // [32-51]

    // Strides
    uint64_t globalStrides[5];  // [52-91]
    uint32_t elementStrides[5]; // [92-111]

    // Format / control
    uint32_t tensorDataType; // [112-115]
    uint32_t interleave;     // [116-119]
    uint32_t swizzle;        // [120-123]
    uint32_t oobFill;        // [124-127]
  } fields;

  // Helpers
  uint32_t get_element_size() const {
    switch (fields.tensorDataType) {
    case TMA_DTYPE_U8:
      return 1;
    case TMA_DTYPE_U16:
    case TMA_DTYPE_F16:
    case TMA_DTYPE_BF16:
      return 2;
    case TMA_DTYPE_U32:
    case TMA_DTYPE_S32:
    case TMA_DTYPE_F32:
    case TMA_DTYPE_F32_FTZ:
    case TMA_DTYPE_TF32:
    case TMA_DTYPE_TF32_FTZ:
      return 4;
    case TMA_DTYPE_U64:
    case TMA_DTYPE_S64:
    case TMA_DTYPE_F64:
      return 8;
    default:
      return 4;
    }
  }
  // Traversal stride for a dimension.  Dimension 0 may only be strided
  // with an interleaved layout; without interleave the field is ignored
  // (CUDA driver API contract), so it reads as 1.  A stored 0 is invalid
  // and reported by validate(); treat it as 1 here to stay total.
  uint32_t traversal_stride(uint32_t dim) const {
    if (dim == 0 && fields.interleave == TMA_INTERLEAVE_NONE)
      return 1;
    uint32_t stride = fields.elementStrides[dim];
    return stride == 0 ? 1 : stride;
  }
  // Elements actually transferred along a dimension: the bounding box
  // spans boxDim positions stepped by the traversal stride.
  uint32_t loaded_box_dim(uint32_t dim) const {
    uint32_t stride = traversal_stride(dim);
    return (fields.boxDim[dim] + stride - 1) / stride;
  }
  // Pure helpers (inline so unit tests can use them without linking
  // tensormap.cc).
  uint32_t get_tile_size_bytes() const {
    if (fields.tensorRank > 4)
      return 0;
    uint64_t total_elements = 1;
    uint32_t dims = num_dims();
    for (uint32_t i = 0; i < dims; i++) {
      total_elements *= loaded_box_dim(i);
      if (total_elements > 0xffffffffull)
        return 0;
    }
    uint64_t bytes = total_elements * get_element_size();
    return bytes > 0xffffffffull ? 0 : static_cast<uint32_t>(bytes);
  }
  // Descriptor legality per the CUDA driver API / PTX tensor rules.
  // Returns nullptr when legal, otherwise a static reason string.  This
  // checks the descriptor in isolation; direction-specific rules (the
  // 8-byte-flip sub-mode is store-only) are checked by the transfer.
  const char *validate() const {
    if (fields.tensorRank > 4)
      return "tensor rank exceeds 5 dimensions";
    if (fields.globalAddress == 0)
      return "global address is null";
    if (fields.tensorDataType > TMA_DTYPE_TF32_FTZ)
      return "unsupported tensor element type";
    if (fields.interleave > TMA_INTERLEAVE_32B)
      return "invalid interleave layout";
    if (fields.oobFill > TMA_OOB_NAN)
      return "invalid out-of-bounds fill mode";
    const uint32_t dims = num_dims();
    if (fields.interleave != TMA_INTERLEAVE_NONE && dims < 3)
      return "interleaved layout requires rank >= 3";
    const uint32_t addr_align =
        fields.interleave == TMA_INTERLEAVE_32B ? 32 : 16;
    if (fields.globalAddress % addr_align != 0)
      return "global address is not aligned for the interleave layout";
    for (uint32_t i = 0; i < dims; i++) {
      if (fields.globalDim[i] == 0)
        return "global dimension is zero";
      if (fields.boxDim[i] == 0 || fields.boxDim[i] > 256)
        return "box dimension is outside 1..256";
      // A stored 0 reads as stride 1: the hardware field is encoded
      // minus one, and descriptors built field-by-field with
      // tensormap.replace commonly leave higher dimensions zeroed.
      if (fields.elementStrides[i] > 8)
        return "element stride is outside 1..8";
    }
    for (uint32_t i = 0; i + 1 < dims; i++) {
      if (fields.globalStrides[i] % addr_align != 0)
        return "global stride is not aligned for the interleave layout";
      if (fields.globalStrides[i] >= (1ull << 40))
        return "global stride is not below 2^40";
    }
    const uint32_t inner_bytes = fields.boxDim[0] * get_element_size();
    if (fields.interleave == TMA_INTERLEAVE_NONE && inner_bytes % 16 != 0)
      return "box inner dimension is not a multiple of 16 bytes";
    switch (fields.swizzle) {
    case TMA_SWIZZLE_NONE:
      break;
    case TMA_SWIZZLE_32B:
    case TMA_SWIZZLE_64B:
    case TMA_SWIZZLE_128B:
    case TMA_SWIZZLE_128B_ATOM_32B:
    case TMA_SWIZZLE_128B_ATOM_32B_FLIP_8B:
    case TMA_SWIZZLE_128B_ATOM_64B: {
      const uint32_t limit = fields.swizzle == TMA_SWIZZLE_32B   ? 32
                             : fields.swizzle == TMA_SWIZZLE_64B ? 64
                                                                 : 128;
      if (fields.interleave == TMA_INTERLEAVE_NONE && inner_bytes > limit)
        return "box inner dimension exceeds the swizzle size";
      break;
    }
    case TMA_SWIZZLE_96B:
      if (fields.interleave != TMA_INTERLEAVE_NONE)
        return "96-byte swizzle requires no interleave layout";
      if (inner_bytes > 96)
        return "box inner dimension exceeds the 96-byte swizzle size";
      break;
    default:
      return "invalid swizzle mode";
    }
    if (fields.interleave == TMA_INTERLEAVE_32B &&
        fields.swizzle != TMA_SWIZZLE_32B)
      return "32-byte interleave requires 32-byte swizzle";
    return nullptr;
  }
  // Signed coords support OOB tile origins (negative coordinates).
  uint64_t calculate_src_addr(const int32_t coords[5]) const {
    int64_t byte_offset = 0;
    uint32_t elem_size = get_element_size();
    uint32_t dims = num_dims();
    for (uint32_t i = 0; i < dims; i++) {
      if (i == 0) {
        byte_offset += static_cast<int64_t>(coords[i]) * elem_size;
      } else {
        byte_offset += static_cast<int64_t>(coords[i]) *
                       static_cast<int64_t>(fields.globalStrides[i - 1]);
      }
    }
    if (byte_offset < 0) {
      return fields.globalAddress - static_cast<uint64_t>(-byte_offset);
    }
    return fields.globalAddress + static_cast<uint64_t>(byte_offset);
  }
  uint32_t num_dims() const { return fields.tensorRank + 1u; }
  bool is_valid() const {
    return fields.tensorRank <= 4 && fields.globalAddress != 0;
  }
  void print() const;

  static tensormap_descriptor_t read_from_shared(memory_space *shared_mem,
                                                 uint32_t addr);
  void write_to_shared(memory_space *shared_mem, uint32_t addr,
                       ptx_thread_info *thd, const ptx_instruction *pI) const;

} tensormap_descriptor_t;

void handle_tensormap_inst(const ptx_instruction *pI, ptx_thread_info *thread);

#endif
