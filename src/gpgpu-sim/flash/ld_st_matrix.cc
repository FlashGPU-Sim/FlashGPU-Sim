#include "ld_st_matrix.h"

#include "../../cuda-sim/ptx_ir.h"
#include "../gpu-sim.h"
#include "../shader.h"

class ptx_recognizer;
typedef void *yyscan_t;
#include "../../trace.h"
#include "ptx.tab.h"

// Implementation documentation: ld_st_matrix.md

// Direction enum for load vs store
enum class MatrixDirection { LOAD, STORE };

// Shape specification for different ldmatrix/stmatrix variants
struct LdMatrixShapeSpec {
  int rows;          // M dimension (matrix height)
  int cols;          // N dimension (matrix width)
  int lanes_per_row; // Threads per row
  int cols_per_lane; // Elements per thread (column-wise)
};

// Get shape specification based on matrix shape option
static LdMatrixShapeSpec get_shape_spec(int matrix_shape) {
  switch (matrix_shape) {
  case M8N8_OPTION:
    return {8, 8, 4, 2}; // 8 rows, 8 cols, 4 lanes/row, 2 cols/lane
  default:
    printf("Error: Unsupported matrix shape option: %d\n", matrix_shape);
    abort();
  }
}


// ldmatrix .m8n16 / .m16n16 (PTX ISA 9.5): 8-bit destination elements,
// optionally expanded from packed 6-bit/4-bit source rows.
//   ldmatrix.sync.aligned.m8n16.x{1,2,4}{.ss}.b8x16.{b6x16_p32,b4x16_p64}
//   ldmatrix.sync.aligned.m8n16.x{1,2,4}{.ss}.s8.s4
//   ldmatrix.sync.aligned.m16n16.x{1,2}.trans{.ss}.b8
//   ldmatrix.sync.aligned.m16n16.x{1,2}.trans{.ss}.b8x16.{b6x16_p32,b4x16_p64}
// A group of four consecutive lanes loads one 16-element row: lane%4
// selects four consecutive columns.  For .m8n16 the group index
// (lane/4) is the row and each matrix takes one destination register.
// For .m16n16 each lane loads two rows, group and group+8, into two
// destination registers per matrix.  Row addresses come from lanes
// matrix*rows + row (8 lanes per .m8n16 matrix, 16 per .m16n16).
// .trans (mandatory for .m16n16) loads the matrix column-major: the
// fragment element (row, col) is read from source row col, element
// index row.  Packed source rows are little-endian contiguous:
// .b6x16_p32 is 16 6-bit elements in a 16-byte row, .b4x16_p64 is 16
// nibbles in a 16-byte row, and .s4 is 16 signed nibbles in 8 bytes,
// sign-extended to .s8.
static bool handle_ldmatrix_wide_inst(const ptx_instruction *pI, core_t *core,
                                      warp_inst_t &inst, bool is_load) {
  int shape = -1;
  for (auto option : pI->get_options()) {
    if (option == M8N16_OPTION || option == M16N16_OPTION) shape = option;
  }
  if (shape == -1) return false;
  // Warp-collective: the functional executor calls this once per active
  // lane, but the handler computes every lane's fragment.  Run it only
  // for the first active lane; re-running would read address registers
  // that register allocation may have reused for the destination.
  for (unsigned lane = 0; lane < core->get_warp_size(); lane++) {
    if (inst.active(lane)) {
      if (inst.current_lane() != lane) return true;
      break;
    }
  }
  auto fail = [&](const char *what) {
    fprintf(stderr, "ldmatrix: unsupported %s in %s\n", what,
            pI->to_string().c_str());
    fflush(stderr);
    abort();
  };
  if (!is_load) fail("stmatrix .m8n16/.m16n16 shape");

  bool is_sync = false, is_aligned = false, is_transpose = false;
  bool dst_b8x16 = false;
  int src_fmt = -1;  // 6 = b6x16_p32, 4 = b4x16_p64
  int num_matrixs = -1;
  for (auto option : pI->get_options()) {
    switch (option) {
    case SYNC_OPTION: is_sync = true; break;
    case ALIGNED_OPTION: is_aligned = true; break;
    case TRANS_OPTION: is_transpose = true; break;
    case M8N16_OPTION:
    case M16N16_OPTION: break;
    case X1_OPTION: num_matrixs = 1; break;
    case X2_OPTION: num_matrixs = 2; break;
    case X4_OPTION: num_matrixs = 4; break;
    case TCGEN05_B8X16_OPTION: dst_b8x16 = true; break;
    case TCGEN05_B6X16_P32_OPTION: src_fmt = 6; break;
    case TCGEN05_B4X16_P64_OPTION: src_fmt = 4; break;
    case CTA_OPTION: break;
    default:
      // Scalar type tokens can also appear in the option list.
      if (option != B8_TYPE && option != S8_TYPE && option != S4_TYPE)
        fail("option");
      break;
    }
  }
  if (!is_sync || !is_aligned) fail("form without .sync.aligned");
  if (num_matrixs == -1) fail("form without .x1/.x2/.x4");
  const bool m16 = shape == M16N16_OPTION;
  if (m16 && !is_transpose) fail(".m16n16 form without .trans");
  if (!m16 && is_transpose) fail(".m8n16.trans form");
  if (m16 && num_matrixs > 2) fail(".m16n16.x4 form");

  const std::list<int> scalar_type_list = pI->get_scalar_type();
  std::vector<int> scalar_types(scalar_type_list.begin(),
                                scalar_type_list.end());
  const bool packed = dst_b8x16 && src_fmt != -1;
  const bool s8_s4 = scalar_types.size() == 2 &&
                     scalar_types[0] == S8_TYPE && scalar_types[1] == S4_TYPE;
  const bool plain_b8 = scalar_types.size() == 1 &&
                        scalar_types[0] == B8_TYPE;
  if (packed && !scalar_types.empty()) fail("dst_fmt/src_fmt with scalar type");
  if (dst_b8x16 != (src_fmt != -1)) fail("dst_fmt/src_fmt pairing");
  if (!packed && !s8_s4 && !plain_b8) fail("element format");
  if (s8_s4 && m16) fail(".m16n16.s8.s4 form");
  if (plain_b8 && !m16) fail(".m8n8/.m8n16 plain .b8 form");

  const int rows = m16 ? 16 : 8;
  const int regs_per_matrix = m16 ? 2 : 1;
  const int num_regs = num_matrixs * regs_per_matrix;
  if (pI->get_num_operands() != 2) fail("operand count");
  if (static_cast<int>(pI->dst().get_vect_nelem()) != num_regs)
    fail("destination register count");

  inst.space.set_type(shared_space);
  int tid_lane0 = ((core->get_gpu()->is_functional_sim() || inst.empty())
                      ? inst.warp_id_func()
                                                        : inst.warp_id()) *
                  core->get_warp_size();
  auto get_u32_value = [](ptx_thread_info *thread, const operand_info &op) {
    return thread->get_operand_value(op, op, U32_TYPE, thread, 0).u32;
  };

  // Fetch one destination byte: fragment element (row, col) of matrix.
  auto fetch = [&](int matrix, int row, int col) -> uint32_t {
    const int source_row = is_transpose ? col : row;
    const int element = is_transpose ? row : col;
    auto address_thread =
        core->get_thread_info()[tid_lane0 + matrix * rows + source_row];
    const uint32_t base = get_u32_value(address_thread, pI->src1());
    auto *smem = core->get_thread_info()[tid_lane0]->m_shared_mem;
    if (plain_b8) {
      uint8_t byte = 0;
      smem->read(base + element, 1, reinterpret_cast<char *>(&byte));
      return byte;
    }
    if (s8_s4) {
      uint8_t byte = 0;
      smem->read(base + element / 2, 1, reinterpret_cast<char *>(&byte));
      int nibble = (byte >> (4 * (element % 2))) & 0xf;
      if (nibble & 0x8) nibble -= 0x10;
      return static_cast<uint32_t>(nibble) & 0xff;
    }
    // Packed 6-bit/4-bit elements, little-endian contiguous in a
    // 16-byte source row; the padding bits are ignored.
    uint8_t row_bytes[16] = {};
    smem->read(base, 16, reinterpret_cast<char *>(row_bytes));
    const int bit = src_fmt * element;
    uint32_t value = 0;
    for (int b = 0; b < src_fmt; b++) {
      const int pos = bit + b;
      value |= static_cast<uint32_t>((row_bytes[pos / 8] >> (pos % 8)) & 1)
               << b;
    }
    return value;
  };

  for (unsigned lane_id = 0; lane_id < core->get_warp_size(); lane_id++) {
    auto thread = core->get_thread_info()[tid_lane0 + lane_id];
    const int group = lane_id / 4;
    const int col_base = (lane_id % 4) * 4;
    ptx_reg_t result_regs[4] = {};
    for (int matrix = 0; matrix < num_matrixs; matrix++) {
      for (int half = 0; half < regs_per_matrix; half++) {
        const int row = m16 ? group + 8 * half : group;
        uint32_t packed_reg = 0;
        for (int e = 0; e < 4; e++)
          packed_reg |= fetch(matrix, row, col_base + e) << (8 * e);
        result_regs[matrix * regs_per_matrix + half].u32 = packed_reg;
      }
    }
    thread->set_vector_operand_values(pI->dst(), result_regs, num_regs);
  }
  return true;
}

// Common implementation for ldmatrix and stmatrix
template <MatrixDirection Direction>
static void handle_ld_st_matrix_inst_impl(const ptx_instruction *pI,
                                          core_t *core, warp_inst_t &inst) {
  constexpr bool is_load = (Direction == MatrixDirection::LOAD);
  const char *inst_name = is_load ? "ldmatrix" : "stmatrix";

  // Matrix load/store encodes shared memory as an opcode modifier rather than
  // through the generic memory operand. Ensure the dynamic instruction enters
  // the shared-memory LD/ST timing path.
  inst.space.set_type(shared_space);

  if (handle_ldmatrix_wide_inst(pI, core, inst, is_load)) return;

  // We need the thread for DPRINTF.
  int tid_lane0 = ((core->get_gpu()->is_functional_sim() || inst.empty())
                      ? inst.warp_id_func()
                                                        : inst.warp_id()) *
                  core->get_warp_size();
  auto thread = core->get_thread_info()[tid_lane0];

  GPPRINTF_INST_EXEC(WIP, "Handling %s\n", pI->to_string().c_str());

  // Process the options.
  bool is_sync = false;
  bool is_aligned = false;

  constexpr int invalid_matrix_shape = -1;
  int matrix_shape = invalid_matrix_shape;

  constexpr int invalid_num_matrixs = -1;
  constexpr int max_num_matrixs = 4;
  int num_matrixs = invalid_num_matrixs;

  bool is_transpose = false;

  // Removed hard-coded m8n8 constants - now using shape-spec instead

  constexpr int invalid_scalar_type = -1;
  int scalar_type = invalid_scalar_type;

  for (auto option : pI->get_options()) {
    switch (option) {
    case SYNC_OPTION:
      is_sync = true;
      break;
    case ALIGNED_OPTION:
      is_aligned = true;
      break;
    case M8N8_OPTION:
      matrix_shape = option;
      break;
    case TRANS_OPTION:
      is_transpose = true;
      break;
    case X1_OPTION:
      num_matrixs = 1;
      break;
    case X2_OPTION:
      num_matrixs = 2;
      break;
    case X4_OPTION:
      num_matrixs = 4;
      break;
    case B8_TYPE:
    case B16_TYPE:
      // Scalar type is consumed below from pI->get_scalar_type(). Depending on
      // the PTX grammar path, the same type token can also appear in options.
      break;
    default:
      fprintf(stderr, "%s: unknown option %d in %s\n", inst_name, option,
              pI->to_string().c_str());
      fflush(stderr);
      abort();
    }
  }

  for (auto scalar_type_option : pI->get_scalar_type()) {
    scalar_type = scalar_type_option;
  }

  /**
   * Sanity check the options. Be strict to avoid future bug.
   */
  assert(matrix_shape == M8N8_OPTION && "Matrix shape must be m8n8");
  assert(num_matrixs != invalid_num_matrixs &&
         "Number of matrixs option is required");
  assert((scalar_type == B16_TYPE || scalar_type == B8_TYPE) &&
         "Scalar type must be b16 or b8");
  assert(is_sync && "ld/stmatrix is always sync");
  assert(is_aligned && "ld/stmatrix is always aligned");
  assert(pI->get_num_operands() == 2 && "ld/stmatrix should have 2 operands");

  // Get shape specification
  LdMatrixShapeSpec spec = get_shape_spec(matrix_shape);

  // Element size in bytes
  int element_size = (scalar_type == B16_TYPE) ? 2 : 1;

  // For ldmatrix: dst is vector register, src1 is address
  // For stmatrix: dst is address, src1 is vector register
  if constexpr (is_load) {
    assert(pI->dst().get_vect_nelem() == (unsigned)num_matrixs &&
           "Destination operand size mismatch in ldmatrix");
  } else {
    assert(pI->src1().get_vect_nelem() == (unsigned)num_matrixs &&
           "Source operand size mismatch in stmatrix");
  }

  GPPRINTF_INST_EXEC(WIP,
                     "%s options: matrix_shape=%d, num_matrixs=%d, "
                     "scalar_type=%d, num_operands=%d\n",
                     inst_name, matrix_shape, num_matrixs, scalar_type,
                     pI->get_num_operands());

  auto get_u32_value = [](ptx_thread_info *thread, const operand_info &op) {
    ptx_reg_t reg = thread->get_operand_value(op, op, U32_TYPE, thread, 0);
    return reg.u32;
  };

  // Get the address operand reference based on direction
  const auto &addr_operand = is_load ? pI->src1() : pI->dst();

  ptx_reg_t result_regs[max_num_matrixs];
  for (unsigned lane_id = 0; lane_id < core->get_warp_size(); lane_id++) {
    auto thread = core->get_thread_info()[tid_lane0 + lane_id];

    // Map lane ID to matrix position using shape-spec
    auto matrix_row_id = lane_id / spec.lanes_per_row;
    auto matrix_col_id = (lane_id % spec.lanes_per_row) * spec.cols_per_lane;

    // For stmatrix: read data from source registers first
    if constexpr (!is_load) {
      thread->get_vector_operand_values(pI->src1(), &result_regs[0],
                                        num_matrixs);
    }

    for (auto matrix_id = 0; matrix_id < num_matrixs; matrix_id++) {

      auto &data = result_regs[matrix_id];

      if (!is_transpose) {
        // Non-transpose: load contiguous elements from same row
        // Thread provides row address, accesses consecutive columns
        auto address_lane_id = matrix_id * spec.rows + matrix_row_id;
        auto address_thread =
            core->get_thread_info()[tid_lane0 + address_lane_id];
        auto base_address = get_u32_value(address_thread, addr_operand);
        uint32_t address = base_address + matrix_col_id * element_size;

        // Number of bytes to transfer: cols_per_lane * element_size
        int transfer_size = spec.cols_per_lane * element_size;

        if constexpr (is_load) {
          thread->m_shared_mem->read(address, transfer_size,
                                     reinterpret_cast<char *>(data.u16_2));
        } else {
          thread->m_shared_mem->write(address, transfer_size,
                                      reinterpret_cast<char *>(data.u16_2),
                                      thread, pI);
        }
      } else {
        // Transpose: load non-contiguous elements from different rows
        // For m8n8.b16: load 2 elements that are spec.rows apart
        // Element 0: (frag_col_base, frag_row) -> offset frag_col_base * 8 +
        // frag_row Element 1: (frag_col_base+1, frag_row) -> offset
        // (frag_col_base+1) * 8 + frag_row

        for (int elem = 0; elem < spec.cols_per_lane; elem++) {
          // Which row to access in the transposed view
          int target_row = matrix_col_id + elem;

          // Get base address from the lane providing this row's address
          auto address_lane_id = matrix_id * spec.rows + target_row;
          auto address_thread =
              core->get_thread_info()[tid_lane0 + address_lane_id];
          auto base_address = get_u32_value(address_thread, addr_operand);

          // Offset within the row (which is the original frag_row)
          uint32_t address = base_address + matrix_row_id * element_size;

          if constexpr (is_load) {
            thread->m_shared_mem->read(
                address, element_size,
                reinterpret_cast<char *>(&data.u16_2[elem]));
          } else {
            thread->m_shared_mem->write(
                address, element_size,
                reinterpret_cast<char *>(&data.u16_2[elem]), thread, pI);
          }
        }
      }

      GPPRINTF_INST_EXEC(WIP,
                         "%s: lane_id=%d, matrix_id=%d, "
                         "matrix_row_id=%d, matrix_col_id=%d, "
                         "data=%04x %04x (transpose=%d)\n",
                         inst_name, lane_id, matrix_id, matrix_row_id,
                         matrix_col_id, result_regs[matrix_id].u16_2[0],
                         result_regs[matrix_id].u16_2[1], is_transpose);
    }

    // For ldmatrix: write to the destination register after loading all
    // matrices
    if constexpr (is_load) {
      thread->set_vector_operand_values(pI->dst(), result_regs[0],
                                        result_regs[1], result_regs[2],
                                        result_regs[3]);
    }
  }
}

void handle_ldmatrix_inst(const ptx_instruction *pI, core_t *core,
                          warp_inst_t &inst) {
  handle_ld_st_matrix_inst_impl<MatrixDirection::LOAD>(pI, core, inst);
}

void handle_stmatrix_inst(const ptx_instruction *pI, core_t *core,
                          warp_inst_t &inst) {
  handle_ld_st_matrix_inst_impl<MatrixDirection::STORE>(pI, core, inst);
}
