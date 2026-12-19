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

// Swizzle modes (in bytes)
#define TMA_SWIZZLE_NONE 0u
#define TMA_SWIZZLE_32B 1u
#define TMA_SWIZZLE_64B 2u
#define TMA_SWIZZLE_128B 3u
#define TMA_SWIZZLE_96B 4u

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
      return 2;
    case TMA_DTYPE_U32:
      return 4;
    case TMA_DTYPE_U64:
      return 8;
    case TMA_DTYPE_F16:
      return 2;
    case TMA_DTYPE_F32:
      return 4;
    case TMA_DTYPE_F64:
      return 8;
    case TMA_DTYPE_BF16:
      return 2;
    default:
      return 4;
    }
  }
  // Pure helpers (inline so unit tests can use them without linking
  // tensormap.cc).
  uint32_t get_tile_size_bytes() const {
    if (fields.tensorRank > 4)
      return 0;
    uint32_t total_elements = 1;
    uint32_t dims = num_dims();
    for (uint32_t i = 0; i < dims; i++) {
      total_elements *= fields.boxDim[i];
    }
    return total_elements * get_element_size();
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

  // Im2col descriptor layout (cuTensorMapEncodeIm2col[Wide] output).  The
  // simulator-internal descriptor reuses the boxDim slots, mirroring how
  // the hardware descriptor repurposes its box fields for im2col:
  //   boxDim[0] = channelsPerPixel
  //   boxDim[1] = pixelsPerColumn
  //   boxDim[2] = packed {lower,upper} W pixel-box corners (int16 each)
  //   boxDim[3] = packed {lower,upper} H pixel-box corners
  //   boxDim[4] = packed {lower,upper} D pixel-box corners
  // Corner offsets follow the driver API: the lower corner is an offset
  // from the first element of the dimension and the upper corner is an
  // offset from the last element, so the traversal window of a spatial
  // dimension d is [lower, globalDim[d]-1+upper] before the instruction's
  // im2col offset shifts it.  Only the corners for the spatial dimensions
  // present in the tensor rank (W for 3D, H/W for 4D, D/H/W for 5D) are
  // meaningful; the rest are zero.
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
  // Packed corners for spatial dimension index 1=W, 2=H, 3=D (the tensor
  // dimension index of that spatial axis; dimension 0 is C).
  uint32_t im2col_packed_corners(unsigned spatial_dim) const {
    return fields.boxDim[spatial_dim + 1];
  }
  uint32_t get_im2col_size_bytes(uint32_t pixels) const {
    return pixels * im2col_channels_per_pixel() * get_element_size();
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
