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
// Sub-byte packed types.  Values match both the PTX tensormap.replace
// .elemtype encoding and CUtensorMapDataType: 13=.b4x16 /
// 16U4_ALIGN8B, 14=.b4x16_p64 / 16U4_ALIGN16B, 15=.b6x16_p32 on loads
// and .b6p2x16 on stores / 16U6_ALIGN16B.  Dimensions count scalar
// lanes, not packed containers.
#define TMA_DTYPE_B4X16 13u
#define TMA_DTYPE_B4X16_P64 14u
#define TMA_DTYPE_B6X16 15u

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
  bool is_subbyte() const { return fields.tensorDataType >= TMA_DTYPE_B4X16; }
  // Bits per scalar element in global memory (0 for unknown types).
  uint32_t get_element_bits() const {
    switch (fields.tensorDataType) {
    case TMA_DTYPE_U8:
      return 8;
    case TMA_DTYPE_U16:
    case TMA_DTYPE_F16:
    case TMA_DTYPE_BF16:
      return 16;
    case TMA_DTYPE_U32:
    case TMA_DTYPE_S32:
    case TMA_DTYPE_F32:
    case TMA_DTYPE_F32_FTZ:
    case TMA_DTYPE_TF32:
    case TMA_DTYPE_TF32_FTZ:
      return 32;
    case TMA_DTYPE_U64:
    case TMA_DTYPE_S64:
    case TMA_DTYPE_F64:
      return 64;
    case TMA_DTYPE_B4X16:
    case TMA_DTYPE_B4X16_P64:
      return 4;
    case TMA_DTYPE_B6X16:
      return 6;
    default:
      return 0;
    }
  }
  // Shared-memory bytes per element.  The padded sub-byte types occupy
  // one byte per lane in shared memory (packed data plus padding); the
  // unpadded .b4x16 type occupies half a byte per lane and reports 0
  // here -- use get_smem_row_bytes() for row sizing.
  uint32_t get_element_size() const {
    if (fields.tensorDataType == TMA_DTYPE_B4X16)
      return 0;
    if (is_subbyte())
      return 1;
    uint32_t bits = get_element_bits();
    return bits == 0 ? 4 : bits / 8;
  }
  // Shared-memory bytes for a row of `elements` dimension-0 elements.
  uint64_t get_smem_row_bytes(uint32_t elements) const {
    if (fields.tensorDataType == TMA_DTYPE_B4X16)
      return elements / 2;
    return uint64_t{elements} * get_element_size();
  }
  // Traversal stride for a dimension.  Dimension 0 may only be strided
  // with an interleaved layout; without interleave the field is ignored
  // (CUDA driver API contract), so it reads as 1.  A stored 0 (common
  // in tensormap.replace-built descriptors) also reads as 1.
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
  // tensormap.cc).  Tile size is the shared-memory footprint, which is
  // also the mbarrier complete-tx byte count.
  uint32_t get_tile_size_bytes() const {
    if (fields.tensorRank > 4)
      return 0;
    uint64_t rows = 1;
    uint32_t dims = num_dims();
    for (uint32_t i = 1; i < dims; i++) {
      rows *= loaded_box_dim(i);
      if (rows > 0xffffffffull)
        return 0;
    }
    uint64_t bytes = rows * get_smem_row_bytes(loaded_box_dim(0));
    return bytes > 0xffffffffull ? 0 : static_cast<uint32_t>(bytes);
  }
  // Signed coords support OOB tile origins (negative coordinates).
  uint64_t calculate_src_addr(const int32_t coords[5]) const {
    int64_t byte_offset = 0;
    uint32_t dims = num_dims();
    for (uint32_t i = 0; i < dims; i++) {
      if (i == 0) {
        byte_offset += static_cast<int64_t>(coords[i]) *
                       static_cast<int64_t>(get_element_bits()) / 8;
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

  // Im2col descriptor layout (cuTensorMapEncodeIm2col output).  The
  // simulator-internal descriptor reuses the boxDim slots, mirroring
  // how the hardware descriptor repurposes its box fields for im2col:
  //   boxDim[0] = channelsPerPixel
  //   boxDim[1] = pixelsPerColumn
  //   boxDim[2] = packed {lower,upper} W pixel-box corners (int16 each)
  //   boxDim[3] = packed {lower,upper} H pixel-box corners
  //   boxDim[4] = packed {lower,upper} D pixel-box corners
  // Corner offsets follow the driver API: the lower corner is an
  // offset from the first element of the dimension and the upper
  // corner is an offset from the last element, so the traversal
  // window of a spatial dimension d is [lower, globalDim[d]-1+upper]
  // before the instruction's im2col offset shifts it.
  static uint32_t pack_im2col_corners(int32_t lower, int32_t upper) {
    return (static_cast<uint32_t>(static_cast<uint16_t>(lower)) << 16) |
           static_cast<uint32_t>(static_cast<uint16_t>(upper));
  }
  static int32_t im2col_corner_lower(uint32_t packed) {
    return static_cast<int16_t>(packed >> 16);
  }
  static int32_t im2col_corner_upper(uint32_t packed) {
    return static_cast<int16_t>(packed & 0xffffu);
  }
  uint32_t im2col_channels_per_pixel() const { return fields.boxDim[0]; }
  uint32_t im2col_pixels_per_column() const { return fields.boxDim[1]; }
  // Packed corners for spatial dimension index 1=W, 2=H, 3=D.
  uint32_t im2col_packed_corners(unsigned spatial_dim) const {
    return fields.boxDim[spatial_dim + 1];
  }
  // Loaded channels per pixel after the dimension-0 traversal stride.
  uint32_t im2col_loaded_channels() const {
    uint32_t stride = traversal_stride(0);
    return (im2col_channels_per_pixel() + stride - 1) / stride;
  }
  uint64_t get_im2col_row_bytes() const {
    return get_smem_row_bytes(im2col_loaded_channels());
  }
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
