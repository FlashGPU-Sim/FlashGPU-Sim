#include "ld_st_matrix.h"
#include "matrix_byte_layout.h"
#include "panic.h"
#include "shared_address.h"
#include "tb_cluster.h"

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

  // We need the thread for DPRINTF.
  int tid_lane0 = (core->get_gpu()->is_functional_sim() ? inst.warp_id_func()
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
    case M16N8_OPTION:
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
    case CTA_OPTION:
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

  if (matrix_shape == M16N8_OPTION) {
    auto fail = [&]() {
      flash_gpgpu_sim::panic("unsupported stmatrix.m16n8 form/address: " +
                             pI->to_string());
    };
    if (is_load || scalar_type != B8_TYPE || !is_transpose || !is_sync ||
        !is_aligned ||
        (num_matrixs != 1 && num_matrixs != 2 && num_matrixs != 4) ||
        pI->get_num_operands() != 2 || inst.active_count() != 32 ||
        !pI->src1().is_vector() ||
        pI->src1().get_vect_nelem() != static_cast<unsigned>(num_matrixs))
      fail();
    const auto space = pI->get_space();
    const bool explicit_shared =
        space == shared_space || pI->membar_level() == CTA_OPTION;
    if (!explicit_shared && space != generic_space && space != undefined_space)
      fail();
    new_addr_type bases[32]{};
    for (int lane = 0; lane < num_matrixs * 8; ++lane) {
      auto *owner = core->get_thread_info()[tid_lane0 + lane];
      const uint64_t raw =
          owner->get_operand_value(pI->dst(), pI->dst(), U64_TYPE, owner, 0)
              .u64;
      if (explicit_shared) {
        if (raw > UINT32_MAX)
          fail();
        bases[lane] = flash_gpgpu_sim::shared_cluster_offset(raw);
      } else {
        unsigned sm;
        addr_t offset;
        if (!flash_gpgpu_sim::decode_shared_generic(raw, &sm, &offset) ||
            sm != owner->get_hw_sid())
          fail();
        bases[lane] = offset;
      }
      if (bases[lane] % 16)
        fail();
    }
    for (unsigned lane = 0; lane < 32; ++lane) {
      auto *owner = core->get_thread_info()[tid_lane0 + lane];
      ptx_reg_t values[4];
      owner->get_vector_operand_values(pI->src1(), values, num_matrixs);
      new_addr_type addresses[16]{};
      for (int matrix = 0; matrix < num_matrixs; ++matrix) {
        for (unsigned byte = 0; byte < 4; ++byte) {
          const auto loc =
              flash_gpgpu_sim::stmatrix_m16n8_trans_byte(lane, byte, matrix);
          const auto address = bases[loc.address_lane] + loc.offset;
          const uint8_t value = values[matrix].u32 >> (8 * byte);
          owner->m_shared_mem->write(address, 1, &value, owner, pI);
          addresses[matrix * 4 + byte] = address;
        }
      }
      inst.set_addr(lane, addresses, num_matrixs * 4);
    }
    inst.data_size = 1;
    return;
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
  inst.data_size = element_size;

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
    return flash_gpgpu_sim::shared_cluster_offset(reg.u32);
  };

  // Get the address operand reference based on direction
  const auto &addr_operand = is_load ? pI->src1() : pI->dst();

  ptx_reg_t result_regs[max_num_matrixs];
  for (unsigned lane_id = 0; lane_id < core->get_warp_size(); lane_id++) {
    auto thread = core->get_thread_info()[tid_lane0 + lane_id];
    new_addr_type addresses[max_num_matrixs * 2]{};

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
        for (int elem = 0; elem < spec.cols_per_lane; ++elem)
          addresses[matrix_id * spec.cols_per_lane + elem] =
              address + elem * element_size;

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
          addresses[matrix_id * spec.cols_per_lane + elem] = address;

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

    // Retain every element address for shared-region bandwidth accounting.
    // Matrix rows can be disjoint, especially for transpose and x2/x4 forms.
    inst.set_addr(lane_id, addresses, num_matrixs * spec.cols_per_lane);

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
