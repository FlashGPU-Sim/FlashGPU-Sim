#include "fabric_endpoint.h"
#include "mbarrier.h"

#include "../../cuda-sim/ptx_ir.h"
#include "../../libcuda/gpgpu_context.h"
#include "../../cuda-sim/ptx_sim.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

class ptx_recognizer;
typedef void *yyscan_t;
#include "ptx.tab.h"

namespace flash_gpgpu_sim {
namespace {

std::mutex g_mutex;
std::map<uint64_t, fabric_endpoint_t> g_endpoints;

[[noreturn]] void fabric_fatal(const ptx_instruction *pI, const char *what) {
  printf("GPGPU-Sim ERROR: fabric %s (fail-closed)\n", what);
  fflush(stdout);
  abort();
}

bool has_option(const ptx_instruction *pI, int option) {
  for (int o : pI->get_options())
    if (o == option) return true;
  return false;
}

uint64_t operand_u64(ptx_thread_info *thread, const operand_info &op) {
  return thread->get_operand_value(op, op, U64_TYPE, thread, 0).u64;
}
uint32_t operand_u32(ptx_thread_info *thread, const operand_info &op) {
  return thread->get_operand_value(op, op, U32_TYPE, thread, 0).u32;
}
// Component i of a bracket operand [a, b{, c}].
uint64_t bracket_u64(ptx_thread_info *thread, const operand_info &op, int i) {
  operand_info comp(op.vec_symbol(i), GPGPU_Context());
  return operand_u64(thread, comp);
}

size_t elem_bytes(unsigned type) {
  switch (type) {
    case B64_TYPE: case U64_TYPE: case S64_TYPE: case F64_TYPE: return 8;
    case B16_TYPE: case U16_TYPE: case S16_TYPE: case F16_TYPE:
    case BF16_TYPE: return 2;
    case B8_TYPE: case U8_TYPE: case S8_TYPE: return 1;
    case BB128_TYPE: return 16;
    default: return 4;
  }
}

float half_to_float(uint16_t h) {
  uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
  float f;
  uint32_t bits;
  if (exp == 0) {
    f = frac * 5.960464477539063e-08f;
    bits = (sign << 31);
    float mag;
    std::memcpy(&mag, &bits, 4);
    return mag + (sign ? -f : f);
  } else if (exp == 31) {
    bits = (sign << 31) | 0x7f800000 | (frac << 13);
  } else {
    bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
  }
  std::memcpy(&f, &bits, 4);
  return f;
}
uint16_t float_to_half(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  uint32_t sign = (bits >> 16) & 0x8000;
  int exp = ((bits >> 23) & 0xff) - 112;
  uint32_t frac = bits & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00 | (frac ? 0x200 : 0);
  if (exp <= 0) {
    if (exp < -10) return sign;
    frac |= 0x800000;
    uint32_t shift = 14 - exp;
    uint32_t half_frac = frac >> shift;
    if ((frac >> (shift - 1)) & 1) half_frac++;
    return sign | half_frac;
  }
  uint32_t half = sign | (exp << 10) | (frac >> 13);
  if ((frac >> 12) & 1) half++;
  return half;
}
float bf16_to_float(uint16_t h) {
  uint32_t bits = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
uint16_t float_to_bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  if ((bits & 0x7fffffff) > 0x7f800000) return 0x7fc0;
  bits += 0x7fff + ((bits >> 16) & 1);
  return bits >> 16;
}

// One reduction element: result = op(old, src).
uint64_t reduce_elem(unsigned op, unsigned type, uint64_t old_v,
                     uint64_t src_v) {
  switch (type) {
    case F16_TYPE: case BF16_TYPE: {
      float a = type == F16_TYPE ? half_to_float(old_v) : bf16_to_float(old_v);
      float b = type == F16_TYPE ? half_to_float(src_v) : bf16_to_float(src_v);
      float r = op == ATOMIC_ADD ? a + b
                : op == ATOMIC_MIN ? std::fmin(a, b) : std::fmax(a, b);
      return type == F16_TYPE ? float_to_half(r) : float_to_bf16(r);
    }
    case F16X2_TYPE: case BF16X2_TYPE: {
      uint64_t out = 0;
      for (int lane = 0; lane < 2; lane++) {
        unsigned t = type == F16X2_TYPE ? F16_TYPE : BF16_TYPE;
        out |= reduce_elem(op, t, (old_v >> (16 * lane)) & 0xffff,
                           (src_v >> (16 * lane)) & 0xffff)
               << (16 * lane);
      }
      return out;
    }
    case F32_TYPE: {
      float a, b;
      uint32_t ua = old_v, ub = src_v;
      std::memcpy(&a, &ua, 4);
      std::memcpy(&b, &ub, 4);
      float r = op == ATOMIC_ADD ? a + b
                : op == ATOMIC_MIN ? std::fmin(a, b) : std::fmax(a, b);
      uint32_t ur;
      std::memcpy(&ur, &r, 4);
      return ur;
    }
    case F64_TYPE: {
      double a, b;
      std::memcpy(&a, &old_v, 8);
      std::memcpy(&b, &src_v, 8);
      double r = op == ATOMIC_ADD ? a + b
                 : op == ATOMIC_MIN ? std::fmin(a, b) : std::fmax(a, b);
      uint64_t ur;
      std::memcpy(&ur, &r, 8);
      return ur;
    }
    case S32_TYPE: {
      int32_t a = old_v, b = src_v;
      int32_t r = op == ATOMIC_ADD ? a + b : op == ATOMIC_MIN ? std::min(a, b)
                  : op == ATOMIC_MAX ? std::max(a, b)
                  : op == ATOMIC_AND ? a & b : op == ATOMIC_OR ? a | b : a ^ b;
      return (uint32_t)r;
    }
    case S64_TYPE: {
      int64_t a = old_v, b = src_v;
      int64_t r = op == ATOMIC_ADD ? a + b : op == ATOMIC_MIN ? std::min(a, b)
                  : op == ATOMIC_MAX ? std::max(a, b)
                  : op == ATOMIC_AND ? a & b : op == ATOMIC_OR ? a | b : a ^ b;
      return (uint64_t)r;
    }
    default: {
      uint64_t r = op == ATOMIC_ADD ? old_v + src_v
                   : op == ATOMIC_MIN ? std::min(old_v, src_v)
                   : op == ATOMIC_MAX ? std::max(old_v, src_v)
                   : op == ATOMIC_AND ? old_v & src_v
                   : op == ATOMIC_OR  ? old_v | src_v : old_v ^ src_v;
      size_t n = elem_bytes(type);
      return n >= 8 ? r : r & ((1ull << (8 * n)) - 1);
    }
  }
}

bool valid_red_combo(unsigned op, unsigned type, bool pullred) {
  switch (op) {
    case ATOMIC_AND: case ATOMIC_OR: case ATOMIC_XOR:
      return type == B32_TYPE || type == B64_TYPE;
    case ATOMIC_MIN: case ATOMIC_MAX:
      return type == U32_TYPE || type == S32_TYPE || type == U64_TYPE ||
             type == S64_TYPE || type == F16_TYPE || type == BF16_TYPE ||
             (pullred && (type == E4M3_TYPE || type == E5M2_TYPE));
    case ATOMIC_ADD:
      return type == U32_TYPE || type == U64_TYPE || type == F16_TYPE ||
             type == BF16_TYPE || type == F32_TYPE ||
             (!pullred && type == F64_TYPE);
    default:
      return false;
  }
}

}  // namespace

void fabric_register_endpoint(const fabric_endpoint_t &endpoint) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_endpoints[endpoint.id] = endpoint;
}
void fabric_clear_endpoints() {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_endpoints.clear();
}

void handle_fabric_inst(const ptx_instruction *pI, ptx_thread_info *thread) {
  const bool submit = has_option(pI, FABRIC_SUBMIT_OPTION);
  const bool wait = has_option(pI, WAIT_OPTION);
  const bool try_get = has_option(pI, FABRIC_TRY_GET_OPTION);
  const bool try_put = has_option(pI, FABRIC_TRY_PUT_OPTION);
  const bool try_red = has_option(pI, FABRIC_TRY_RED_OPTION);
  const bool try_pullred = has_option(pI, FABRIC_TRY_PULLRED_OPTION);
  const bool try_atom = has_option(pI, FABRIC_TRY_ATOM_OPTION);
  const bool tensor = has_option(pI, TENSOR_OPTION);

  if (tensor)
    fabric_fatal(pI, "tensor form requires sm_107f endpoint transport, "
                     "not modelled");
  if (submit) {
    // fabric.submit{.op_restrict::fetching} and
    // fabric.submit.commit_group: operations execute synchronously in
    // this model, so submission is already complete.
    return;
  }
  if (wait) {
    // fabric.wait / .sync_restrict::read N / deprecated ::reads (no
    // effect): synchronous execution leaves nothing pending.
    return;
  }
  if (!try_get && !try_put && !try_red && !try_pullred && !try_atom)
    fabric_fatal(pI, "unrecognized fabric sub-operation");
  if (!has_option(pI, MBAR_REPORT_FABRIC_OPTION))
    fabric_fatal(pI, "missing .mbarrier::report::fabric");
  if (has_option(pI, ACC_F16_OPTION) || has_option(pI, ACC_F32_OPTION))
    fabric_fatal(pI, ".acc::f16/.acc::f32 accumulation not modelled");

  const unsigned nops = pI->get_num_operands();
  const bool counted = has_option(pI, COUNTED_BYTES_OPTION);
  const bool cp_mask = has_option(pI, CP_MASK_OPTION);
  const bool multimem = has_option(pI, MULTIMEM_OPTION);
  if (counted && cp_mask)
    fabric_fatal(pI, ".counted::bytes with .cp_mask");

  // Operand layouts (cache_policy operand, when present, is last and
  // ignored beyond validation by the parser):
  //  try_get:     [dst], [leId, off], size, [mbar]
  //  try_put/red: [leId, off{, counterOff}], [src], size, [mbar]{, mask}
  //  try_pullred: [dst], [leId, off], size, [mbar], membermask
  //  try_atom:    [leId, off], [smem_dst], [smem_src], [mbar]
  uint64_t le_id, data_off, counter_off = 0;
  uint32_t smem_addr, mbar_addr;
  uint64_t size = 16;
  uint16_t bytemask = 0xffff;
  const operand_info *endpoint_op;
  if (try_get || try_pullred) {
    if (nops < 4) fabric_fatal(pI, "too few operands");
    smem_addr = operand_u32(thread, pI->dst());
    endpoint_op = &pI->src1();
    size = operand_u64(thread, pI->src2());
    mbar_addr = operand_u32(thread, pI->src3());
    if (try_pullred) {
      if (nops < 5) fabric_fatal(pI, "try_pullred missing membermask");
      uint32_t mask = operand_u32(thread, pI->src4());
      if (mask != 0xffffffffu)
        fabric_fatal(pI, "try_pullred membermask must be 0xFFFFFFFF");
      // Warp-collective: only lane 0 performs the transfer.
      if (thread->get_laneid() != 0) return;
    }
  } else if (try_atom) {
    if (nops < 4) fabric_fatal(pI, "too few operands");
    endpoint_op = &pI->dst();
    smem_addr = operand_u32(thread, pI->src1());  // old-value destination
    mbar_addr = operand_u32(thread, pI->src3());
  } else {
    if (nops < 4) fabric_fatal(pI, "too few operands");
    endpoint_op = &pI->dst();
    smem_addr = operand_u32(thread, pI->src1());
    size = operand_u64(thread, pI->src2());
    mbar_addr = operand_u32(thread, pI->src3());
    if (cp_mask) {
      if (nops < 5) fabric_fatal(pI, ".cp_mask missing bytemask operand");
      bytemask = operand_u32(thread, pI->src4()) & 0xffff;
    }
  }
  le_id = bracket_u64(thread, *endpoint_op, 0);
  data_off = bracket_u64(thread, *endpoint_op, 1);
  if (counted) {
    if (endpoint_op->get_double_operand_type() != 5)
      fabric_fatal(pI, ".counted::bytes requires [leId, off, counterOff]");
    counter_off = bracket_u64(thread, *endpoint_op, 2);
  }

  if (!try_atom) {
    if (size == 0 || size % 16 != 0)
      fabric_fatal(pI, "size must be a nonzero multiple of 16");
    if ((smem_addr & 15) || (data_off & 15))
      fabric_fatal(pI, "shared/endpoint offsets must be 16-byte aligned");
  }
  const uint32_t complete_count =
      (try_get || try_pullred) ? (uint32_t)size
      : try_atom               ? 1
                               : (uint32_t)(size / 16);
  const bool want_16b = !(try_get || try_pullred);
  if (want_16b && !has_option(pI, MBAR_COMPLETE_TX_16B_OPTION))
    fabric_fatal(pI, "missing .mbarrier::complete_tx::16B");
  if (!want_16b && !has_option(pI, TMA_MBAR_COMPLETE_BYTES))
    fabric_fatal(pI, "missing .mbarrier::complete_tx::bytes");

  fabric_endpoint_t endpoint;
  bool found;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_endpoints.find(le_id);
    found = it != g_endpoints.end();
    if (found) endpoint = it->second;
  }
  uint8_t report = FABRIC_REPORT_OK;
  if (!found)
    report = FABRIC_REPORT_UNKNOWN_ENDPOINT;
  else if (endpoint.multicast != multimem && !try_get && !try_atom &&
           !try_pullred)
    report = FABRIC_REPORT_WRONG_KIND;
  else if ((try_get || try_atom) && endpoint.multicast)
    report = FABRIC_REPORT_WRONG_KIND;
  else if (try_pullred && !endpoint.multicast)
    report = FABRIC_REPORT_WRONG_KIND;

  memory_space *gmem = thread->get_global_memory();
  memory_space *smem = thread->m_shared_mem;
  std::vector<uint8_t> buf(size);
  if (report == FABRIC_REPORT_OK) {
    for (const auto &member : endpoint.members) {
      if (data_off + size > member.len) {
        report = FABRIC_REPORT_DATA_RANGE;
        break;
      }
      if (counted && counter_off + 8 > member.len) {
        report = FABRIC_REPORT_COUNTER_RANGE;
        break;
      }
    }
  }
  if (report != FABRIC_REPORT_OK) {
    fabric_complete_tx(thread, mbar_addr, complete_count, report);
    return;
  }

  if (try_get) {
    const auto &member = endpoint.members[0];
    gmem->read(member.base + data_off, size, buf.data());
    smem->write(smem_addr, size, buf.data(), thread, pI);
  } else if (try_put) {
    smem->read(smem_addr, size, buf.data());
    for (const auto &member : endpoint.members) {
      if (cp_mask) {
        for (uint64_t chunk = 0; chunk < size / 16; chunk++)
          for (int byte = 0; byte < 16; byte++)
            if (bytemask & (1u << byte))
              gmem->write(member.base + data_off + chunk * 16 + byte, 1,
                          &buf[chunk * 16 + byte], thread, pI);
      } else {
        gmem->write(member.base + data_off, size, buf.data(), thread, pI);
      }
      if (counted) {
        uint64_t counter = 0;
        gmem->read(member.base + counter_off, 8, &counter);
        counter += size;
        gmem->write(member.base + counter_off, 8, &counter, thread, pI);
      }
    }
  } else if (try_red || try_pullred) {
    const unsigned op = pI->get_atomic();
    const unsigned type = pI->get_type();
    if (!valid_red_combo(op, type, try_pullred))
      fabric_fatal(pI, "invalid reduction op/type combination");
    const size_t elem = elem_bytes(type);
    if (try_pullred) {
      // Reduce across members into shared memory.
      std::vector<uint8_t> acc(size, 0);
      bool first = true;
      for (const auto &member : endpoint.members) {
        gmem->read(member.base + data_off, size, buf.data());
        if (first) {
          acc = buf;
          first = false;
        } else {
          for (uint64_t off = 0; off < size; off += elem) {
            uint64_t a = 0, b = 0;
            std::memcpy(&a, &acc[off], elem);
            std::memcpy(&b, &buf[off], elem);
            uint64_t r = reduce_elem(op, type, a, b);
            std::memcpy(&acc[off], &r, elem);
          }
        }
      }
      smem->write(smem_addr, size, acc.data(), thread, pI);
    } else {
      smem->read(smem_addr, size, buf.data());
      for (const auto &member : endpoint.members) {
        std::vector<uint8_t> old(size);
        gmem->read(member.base + data_off, size, old.data());
        for (uint64_t off = 0; off < size; off += elem) {
          uint64_t a = 0, b = 0;
          std::memcpy(&a, &old[off], elem);
          std::memcpy(&b, &buf[off], elem);
          uint64_t r = reduce_elem(op, type, a, b);
          std::memcpy(&old[off], &r, elem);
        }
        gmem->write(member.base + data_off, size, old.data(), thread, pI);
        if (counted) {
          uint64_t counter = 0;
          gmem->read(member.base + counter_off, 8, &counter);
          counter += size;
          gmem->write(member.base + counter_off, 8, &counter, thread, pI);
        }
      }
    }
  } else if (try_atom) {
    const unsigned op = pI->get_atomic();
    const unsigned type = pI->get_type();
    const size_t elem = elem_bytes(type);
    const uint32_t smem_src = operand_u32(thread, pI->src2());
    if ((smem_addr & 15) || (smem_src & 15))
      fabric_fatal(pI, "try_atom shared pointers must be 16-byte aligned");
    if (data_off % elem != 0)
      fabric_fatal(pI, "try_atom offset misaligned for element type");
    const auto &member = endpoint.members[0];
    if (data_off + elem > member.len) {
      fabric_complete_tx(thread, mbar_addr, 1, FABRIC_REPORT_DATA_RANGE);
      return;
    }
    const uint32_t lane_off = data_off & 0xf;
    uint64_t old_v = 0, src_v = 0, cmp_v = 0;
    gmem->read(member.base + data_off, elem, &old_v);
    smem->read(smem_src + lane_off, elem, &src_v);
    uint64_t new_v;
    if (op == ATOMIC_EXCH) {
      new_v = src_v;
    } else if (op == ATOMIC_CAS) {
      smem->read(smem_src + 16 + lane_off, elem, &cmp_v);
      // Source lower 16B is compare, upper 16B is swap.
      new_v = (old_v == src_v) ? cmp_v : old_v;
    } else if (valid_red_combo(op, type, false) ||
               type == F16X2_TYPE || type == BF16X2_TYPE ||
               type == F32_TYPE || type == F64_TYPE) {
      new_v = reduce_elem(op, type, old_v, src_v);
    } else {
      fabric_fatal(pI, "invalid try_atom op/type combination");
    }
    gmem->write(member.base + data_off, elem, &new_v, thread, pI);
    smem->write(smem_addr + lane_off, elem, &old_v, thread, pI);
  }
  fabric_complete_tx(thread, mbar_addr, complete_count, FABRIC_REPORT_OK);
}

}  // namespace flash_gpgpu_sim
