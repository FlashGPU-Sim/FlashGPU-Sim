#include "../../panic.h"
#include "../decode/fp32x2_operand.h"
#include "../decode/mixed_precision_operand.h"
#include "../decode/operand_parser.h"
#include "../decode/scaled_unpack_operand.h"
#include "../decode/tma_load_operand.h"
#include "../decode/tmem_instruction.h"
#include "../decode/wgmma_instruction.h"
#include "projection_internal.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace flash_gpgpu_sim {
namespace sass {
namespace projection_detail {
namespace {
unsigned integer_profile_index(const std::string &base) {
  if (base == "SHFL" || base == "MATCH" || base == "REDUX" || base == "CREDUX")
    return 5;
  if (base == "IMAD" || base == "UIMAD")
    return 3;
  return 0;
}

unsigned fp32_profile_index(const std::string &base) {
  if (base == "FMNMX" || base == "FMNMX3" || base == "HMNMX2" ||
      base == "VHMNMX")
    return 1;
  if (base == "FMUL" || base == "UFMUL" || base == "FMUL2" || base == "HMUL2")
    return 2;
  if (base == "FFMA" || base == "UFFMA" || base == "HFMA2" || base == "FFMA2" ||
      base == "FHFMA")
    return 3;
  return 0;
}

unsigned tensor_profile_index(const std::string &opcode) {
  const bool integer = has_modifier(opcode, "S8") || has_modifier(opcode, "U8");
  if (has_modifier(opcode, "16816"))
    return integer ? 6 : 0;
  if (has_modifier(opcode, "1688")) {
    if (has_modifier(opcode, "TF32"))
      return 1;
    if (has_modifier(opcode, "BF16"))
      return 4;
    return 3;
  }
  if (has_modifier(opcode, "16832"))
    return 2;
  if (has_modifier(opcode, "1684"))
    return 5;
  return 0;
}

struct wgmma_shape {
  unsigned n = 0;
  unsigned k = 0;
};

wgmma_shape parse_wgmma_shape(const std::string &opcode) {
  const size_t prefix = opcode.find(".64x");
  if (prefix == std::string::npos)
    panic("unsupported SASS WGMMA shape for opcode " + opcode);
  const size_t n_begin = prefix + 4;
  const size_t separator = opcode.find('x', n_begin);
  const size_t k_begin =
      separator == std::string::npos ? std::string::npos : separator + 1;
  const size_t suffix = k_begin == std::string::npos
                            ? std::string::npos
                            : opcode.find('.', k_begin);
  if (separator == std::string::npos || suffix == std::string::npos)
    panic("unsupported SASS WGMMA shape for opcode " + opcode);

  wgmma_shape result;
  const auto dimension = [&opcode](size_t begin, size_t end) {
    const std::string text = opcode.substr(begin, end - begin);
    if (text.empty() || !std::isdigit(static_cast<unsigned char>(text.front())))
      panic("unsupported SASS WGMMA shape for opcode " + opcode);
    char *tail = nullptr;
    errno = 0;
    const auto value = std::strtoul(text.c_str(), &tail, 10);
    if (errno != 0 || tail != text.c_str() + text.size() ||
        value > std::numeric_limits<unsigned>::max())
      panic("unsupported SASS WGMMA shape for opcode " + opcode);
    return static_cast<unsigned>(value);
  };
  result.n = dimension(n_begin, separator);
  result.k = dimension(k_begin, suffix);
  if (result.n == 0 || result.k == 0)
    panic("unsupported SASS WGMMA shape for opcode " + opcode);
  return result;
}

unsigned wgmma_shape_value(unsigned shape_n,
                           const std::array<unsigned, 4> &table) {
  if (shape_n <= 8)
    return table[0];
  if (shape_n <= 16)
    return table[1];
  if (shape_n <= 32)
    return table[2];
  if (shape_n <= 64)
    return table[3];
  return table[3] * ((shape_n + 63) / 64);
}

unsigned wgmma_completion_value(unsigned shape_n,
                                const std::array<unsigned, 4> &table) {
  if (shape_n <= 8)
    return table[0];
  if (shape_n <= 16)
    return table[1];
  if (shape_n <= 32)
    return table[2];
  // The completion tail is an asynchronous pipeline drain, not additional
  // tensor work.  Native N=128/176/256 sweeps retain one tail rather than one
  // tail per 64-column slice.
  return table[3];
}

unsigned wgmma_compute_cycles(const wgmma_shape &shape,
                              unsigned work_per_cycle) {
  if (work_per_cycle == 0)
    panic("SASS WGMMA compute throughput must be nonzero");
  const unsigned long long work =
      2ull * 64ull * static_cast<unsigned long long>(shape.n) * shape.k;
  return static_cast<unsigned>(std::max<unsigned long long>(
      1, (work + work_per_cycle - 1) / work_per_cycle));
}

} // namespace

void classify(const instruction &source, const timing_profile &profile,
              timing_instruction &target) {
  const std::string base = base_opcode(source.opcode);
  const bool uniform_arithmetic =
      base == "UF2I" || base == "UFADD" || base == "UFMUL" || base == "UFFMA" ||
      base == "UI2F" || base == "UIADD3" || base == "UIMAD" ||
      base == "UISETP" || base == "UFSETP" || base == "UFSEL" ||
      base == "ULEA" || base == "ULOP3" || base == "UPLOP3" || base == "UMOV" ||
      base == "UPRMT" || base == "USEL" || base == "USGXT" || base == "USHF" ||
      base == "UVIMNMX" || base == "UFLO" || base == "UBREV";
  const bool uniform_data_movement = base == "UP2UR";
  target.op = ALU_OP;
  target.oprnd_type = INT_OP;
  target.sp_op = INT__OP;
  target.op_pipe = INTP__OP;
  const unsigned integer_index = integer_profile_index(base);
  target.latency = profile.integer_latency[integer_index];
  target.initiation_interval = profile.integer_initiation[integer_index];

  using tcinfo = inst_t::tcgen05_static_info_t;
  if (base == "UTCHMMA" || base == "UTCQMMA" || base == "UTCOMMA" ||
      base == "UTCIMMA" || base == "UTCCP" || base == "UTCBAR" ||
      base == "UTCSHIFT") {
    target.tcgen05_info.operation = base == "UTCCP"      ? tcinfo::COPY
                                    : base == "UTCSHIFT" ? tcinfo::SHIFT
                                    : base == "UTCBAR"   ? tcinfo::COMMIT
                                                         : tcinfo::MMA;
    target.tcgen05_info.cta_group = has_modifier(source.opcode, "2CTA") ? 2 : 1;
    if (base == "UTCCP") {
      target.tcgen05_info.timing_index =
          has_modifier(source.opcode, "4dp256bit")                  ? 4
          : has_modifier(source.opcode, "128dp128bit")              ? 1
          : source.opcode.find("2x64dp128bit") != std::string::npos ? 2
          : has_modifier(source.opcode, "4x32dp128bit")             ? 3
                                                                    : 0;
    }
    if (base != "UTCBAR") {
      target.op = TENSOR_CORE_OP;
      target.sp_op = TENSOR__OP;
      target.op_pipe = TENSOR_CORE__OP;
    }
    target.latency = target.initiation_interval = 1;
  } else if (base == "LDTM" || base == "STTM") {
    unsigned words = tmem_transfer_words(source.opcode);
    target.tcgen05_info.ordinary_tmem_load =
        source.opcode == "LDTM" ||
        source.opcode == "LDTM.x" + std::to_string(words);
    if (!words)
      panic("unqualified native TMEM transfer");
    const auto layout = decode_tmem_transfer(source.opcode);
    if (layout.lanes == 32)
      target.tcgen05_info.transfer_shape = tcinfo::ROWS32;
    else if (layout.half >= 0)
      target.tcgen05_info.transfer_shape = tcinfo::ROWS16_32B;
    else if (source.opcode.find(".16dp64bit") != std::string::npos)
      target.tcgen05_info.transfer_shape = tcinfo::ROWS16_64B;
    else if (source.opcode.find(".16dp128bit") != std::string::npos)
      target.tcgen05_info.transfer_shape = tcinfo::ROWS16_128B;
    else if (source.opcode.find(".16dp256bit") != std::string::npos)
      target.tcgen05_info.transfer_shape = tcinfo::ROWS16_256B;
    target.tcgen05_info.packed_transfer = layout.packed;
    target.tcgen05_info.operation =
        base == "LDTM" ? tcinfo::LOAD : tcinfo::STORE;
    for (; words > 1; words >>= 1)
      ++target.tcgen05_info.timing_index;
    target.op = TENSOR_CORE_OP;
    target.sp_op = TENSOR__OP;
    target.op_pipe = TENSOR_CORE__OP;
    target.latency = target.initiation_interval = 1;
  } else if (source.opcode == "FENCE.VIEW.ASYNC.T") {
    target.tcgen05_info.operation = tcinfo::WAIT_ST;
    target.latency = target.initiation_interval = 1;
  } else if (base == "UTCATOMSWS") {
    target.latency = target.initiation_interval = 1;
  } else if (base == "LD" || base == "LDG" || base == "LDS" || base == "LDL" ||
             base == "LDC" || base == "LDCU" || base == "ULDC") {
    target.op = LOAD_OP;
    target.op_pipe = MEM__OP;
    target.memory_op = memory_load;
    target.data_size = memory_width(source.opcode);
    target.space = memory_space_t(base == "LD"    ? generic_space
                                  : base == "LDG" ? global_space
                                  : base == "LDS" ? shared_space
                                  : base == "LDL" ? local_space
                                                  : const_space);
    target.cache_op =
        has_modifier(source.opcode, "LU")                     ? CACHE_LAST_USE
        : base == "LDG" && has_modifier(source.opcode, "GPU") ? CACHE_GLOBAL
        : base == "LDG" && has_modifier(source.opcode, "SYS") ? CACHE_VOLATILE
                                                              : CACHE_ALL;
    target.latency = 1;
    target.initiation_interval = 1;
    if (base == "LDS")
      target.set_mio_client();
  } else if (base == "ST" || base == "STG" || base == "STS" || base == "STL") {
    target.op = STORE_OP;
    target.op_pipe = MEM__OP;
    target.memory_op = memory_store;
    target.data_size = memory_width(source.opcode);
    target.space = memory_space_t(base == "ST"    ? generic_space
                                  : base == "STG" ? global_space
                                  : base == "STS" ? shared_space
                                                  : local_space);
    target.cache_op = CACHE_WRITE_BACK;
    target.latency = 1;
    target.initiation_interval = 1;
    if (base == "STS")
      target.set_mio_client();
  } else if (source.opcode == "UMEMSETS.64") {
    target.op = STORE_OP;
    target.op_pipe = MEM__OP;
    target.memory_op = memory_store;
    target.data_size = 8;
    target.space = memory_space_t(shared_space);
    target.cache_op = CACHE_UNDEFINED;
    target.latency = target.initiation_interval = 1;
  } else if (base == "LDSM" || base == "STSM") {
    target.op = base == "LDSM" ? TENSOR_CORE_LOAD_OP : TENSOR_CORE_STORE_OP;
    target.op_pipe = MEM__OP;
    target.memory_op = base == "LDSM" ? memory_load : memory_store;
    target.data_size = has_modifier(source.opcode, "MT168")  ? 1
                       : has_modifier(source.opcode, "MT88") ? 2
                                                             : 4;
    target.space = memory_space_t(shared_space);
    target.cache_op = CACHE_UNDEFINED;
    target.latency = 1;
    target.initiation_interval = 1;
    // Matrix shared-memory operations enter through the MIO frontend before
    // consuming the SM-wide shared data path.
    target.set_mio_client();
  } else if (base == "ATOMG" || base == "REDG" || base == "UREDGR" ||
             uses_shared_atomic_timing_proxy(source)) {
    target.op = LOAD_OP;
    target.op_pipe = MEM__OP;
    target.memory_op = memory_load;
    target.data_size = has_modifier(source.opcode, "64") ? 8 : 4;
    target.set_release_memory(base == "UREDGR");
    target.set_async_reduction(base == "UREDGR");
    target.space = memory_space_t(global_space);
    // Global atomics are serviced below L1. The SASS functional frontend has
    // already performed the architectural RMW, so this is a timing-only
    // atomic transaction: it must wait for the backend response without
    // invoking the PTX functional callback a second time.
    // ATOMS.ADD uses this same coarse L2 proxy until shared-atomic timing is
    // calibrated. Its functional RMW remains in CTA shared memory; runtime
    // maps only the timing request into the reserved shared generic window.
    target.cache_op = CACHE_GLOBAL;
    target.set_atomic(false);
    target.latency = 1;
    target.initiation_interval = 1;
  } else if (base == "UGETNEXTWORKID") {
    target.op = INTP_OP;
    target.op_pipe = INTP__OP;
    target.latency = target.initiation_interval = 1;
  } else if (base == "LDGSTS") {
    target.op = ASYNC_COPY_OP;
    target.op_pipe = CP_ASYNC__OP;
    target.memory_op = memory_load;
    target.data_size = source.opcode.find(".128") != std::string::npos  ? 16
                       : source.opcode.find(".64") != std::string::npos ? 8
                                                                        : 4;
    target.space = memory_space_t(global_space);
    target.cache_op = CACHE_ALL;
    target.latency = profile.cp_async_latency;
    target.initiation_interval = profile.cp_async_initiation;
    target.m_is_ldgsts = true;
  } else if (base == "LDGDEPBAR") {
    target.op = ASYNC_COPY_OP;
    target.op_pipe = CP_ASYNC__OP;
    target.latency = profile.cp_async_commit_latency;
    target.initiation_interval = profile.cp_async_commit_initiation;
    target.m_is_ldgdepbar = true;
  } else if (base == "ARRIVES") {
    const bool transaction_count =
        source.opcode == "ARRIVES.LDGSTSBAR.64.TRANSCNT";
    const bool arrival_count = source.opcode == "ARRIVES.LDGSTSBAR.64.ARVCNT";
    if (!transaction_count && !arrival_count)
      panic(
          "unsupported SASS cp.async mbarrier arrival projection for opcode " +
          source.opcode);
    target.op = ASYNC_COPY_OP;
    target.op_pipe = CP_ASYNC__OP;
    target.latency = profile.cp_async_commit_latency;
    target.initiation_interval = profile.cp_async_commit_initiation;
    target.m_is_cp_async_mbarrier_arrive = true;
    inst_t::async_copy_static_info_t info;
    info.mbarrier_increment_pending = transaction_count;
    target.set_async_copy_static_info(info);
  } else if (source.opcode == "DEPBAR.LE" && source.operands_structured &&
             source.operands.size() == 2 &&
             source.operands[0].kind == operand_kind::kScoreboardRegister &&
             source.operands[0].index == 0 &&
             source.operands[1].kind == operand_kind::kImmediate &&
             source.operands[1].immediate >= 0) {
    target.op = ASYNC_COPY_OP;
    target.op_pipe = CP_ASYNC__OP;
    target.latency = profile.cp_async_wait_latency;
    target.initiation_interval = profile.cp_async_wait_initiation;
    target.m_is_depbar = true;
    inst_t::async_copy_static_info_t wait_info;
    wait_info.shares_bulk_wait_scoreboard = true;
    target.set_async_copy_static_info(wait_info);
    target.m_depbar_group_no =
        static_cast<unsigned>(source.operands[1].immediate);
    // Native DEPBAR is shared by ordinary cp.async and TMA store bulk groups.
    // Runtime state selects the live producer class when the wait issues.
    inst_t::tma_static_info_t info;
    info.tma_type = inst_t::tma_static_info_t::TMA_BULK_WAIT;
    info.bulk_wait_num = target.m_depbar_group_no;
    target.set_tma_static_info(info);
  } else if (base == "FADD" || base == "FMUL" || base == "FFMA" ||
             base == "FADD2" || base == "FMUL2" || base == "FFMA2" ||
             base == "FMNMX" || base == "FMNMX3" || base == "FSET" ||
             base == "FSETP" || base == "FCHK" || base == "UFSETP" ||
             base == "FSEL" || base == "UFSEL" || base == "F2F" ||
             base == "F2FP" || base == "F2I" || base == "I2F" ||
             base == "I2FP" || base == "UF2I" || base == "UI2F" ||
             base == "UFADD" || base == "UFMUL" || base == "UFFMA" ||
             base == "HADD2" || base == "HFMA2" ||
             source.opcode == "HMUL2.BF16_V2" ||
             source.opcode == "HMNMX2.BF16_V2" ||
             source.opcode == "VHMNMX.BF16_V2" || base == "FHFMA" ||
             base == "FHADD") {
    target.op = SP_OP;
    target.oprnd_type = FP_OP;
    target.sp_op = (base == "FMUL" || base == "UFMUL" || base == "FMUL2" ||
                    base == "HMUL2")
                       ? FP_MUL_OP
                       : FP__OP;
    target.op_pipe = SP__OP;
    const unsigned fp32_index = fp32_profile_index(base);
    target.latency = profile.fp32_latency[fp32_index];
    target.initiation_interval = profile.fp32_initiation[fp32_index];
  } else if (base == "MUFU") {
    target.op = SFU_OP;
    target.oprnd_type = FP_OP;
    target.sp_op = has_modifier(source.opcode, "EX2") ? FP_EXP_OP : FP__OP;
    target.op_pipe = SFU__OP;
    target.latency = profile.sfu_latency;
    target.initiation_interval = profile.sfu_initiation;
    target.set_mio_client();
  } else if (is_hgmma_commit_group_sentinel(source)) {
    inst_t::wgmma_static_info_t info;
    info.operation = inst_t::wgmma_static_info_t::WGMMA_COMMIT_GROUP;
    target.set_wgmma_static_info(info);
  } else if (base == "HGMMA" || base == "QGMMA" || base == "IGMMA" ||
             base == "BGMMA") {
    const wgmma_shape shape = parse_wgmma_shape(source.opcode);
    const bool register_a = source.operands_structured &&
                            source.operands.size() > 1 &&
                            source.operands[1].kind == operand_kind::kRegister;
    const bool integer = base == "IGMMA" || base == "BGMMA";
    const unsigned throughput_index = base == "QGMMA"                       ? 2
                                      : base == "IGMMA"                     ? 3
                                      : base == "BGMMA"                     ? 4
                                      : has_modifier(source.opcode, "TF32") ? 1
                                                                            : 0;
    const std::array<unsigned, 4> &latency =
        register_a ? profile.wgmma_rs_latency : profile.wgmma_ss_latency;
    const std::array<unsigned, 4> &initiation =
        register_a ? profile.wgmma_rs_initiation : profile.wgmma_ss_initiation;
    const std::array<unsigned, 4> &completion =
        register_a ? (integer ? profile.wgmma_int_rs_completion
                              : profile.wgmma_rs_completion)
                   : (integer ? profile.wgmma_int_ss_completion
                              : profile.wgmma_ss_completion);
    target.op = TENSOR_CORE_OP;
    target.oprnd_type = integer ? INT_OP : FP_OP;
    target.sp_op = TENSOR__OP;
    target.op_pipe = TENSOR_CORE__OP;
    target.latency = wgmma_shape_value(shape.n, latency);
    target.initiation_interval = wgmma_shape_value(shape.n, initiation);
    target.wgmma_compute_latency = wgmma_compute_cycles(
        shape, profile.wgmma_compute_throughput[throughput_index]);
    target.wgmma_completion_tail_latency =
        wgmma_completion_value(shape.n, completion);

    inst_t::wgmma_static_info_t info;
    info.operation = inst_t::wgmma_static_info_t::WGMMA_MMA_ASYNC;
    info.accumulator_bytes_per_thread = (shape.n / 2) * sizeof(uint32_t);
    info.register_a_registers_per_thread = register_a ? 4 : 0;
    info.commit_group_after_issue =
        std::any_of(source.operands.begin(), source.operands.end(),
                    [](const operand &value) {
                      return value.kind == operand_kind::kScoreboardRegister;
                    });
    target.set_wgmma_static_info(info);
  } else if (base == "HMMA") {
    target.op = TENSOR_CORE_OP;
    target.tensor_register_only = true;
    target.oprnd_type = FP_OP;
    target.sp_op = TENSOR__OP;
    target.op_pipe = TENSOR_CORE__OP;
    const unsigned tensor_index = tensor_profile_index(source.opcode);
    target.latency = profile.tensor_latency[tensor_index];
    target.initiation_interval = profile.tensor_initiation[tensor_index];
  } else if (source.opcode == "WARPGROUP.DEPBAR.LE") {
    if (!source.operands_structured || source.operands.size() != 2 ||
        source.operands[0].kind != operand_kind::kScoreboardRegister ||
        source.operands[1].kind != operand_kind::kImmediate ||
        source.operands[1].immediate < 0)
      panic("unsupported SASS warpgroup wait timing projection");
    inst_t::wgmma_static_info_t info;
    info.operation = inst_t::wgmma_static_info_t::WGMMA_WAIT_GROUP;
    info.wait_group_num = static_cast<unsigned>(source.operands[1].immediate);
    target.set_wgmma_static_info(info);
  } else if (base == "BRA" || base == "BRX" || base == "BRXU" ||
             base == "BSSY" || base == "BSYNC" || base == "BREAK" ||
             base == "WARPSYNC" || base == "ENDCOLLECTIVE") {
    target.op = BRANCH_OP;
  } else if (base == "CALL" || base == "RET") {
    target.op = CALL_OPS;
  } else if (base == "EXIT") {
    target.op = EXIT_OPS;
  } else if (base == "UCGABAR_ARV" || base == "UCGABAR_WAIT") {
    target.op = BARRIER_OP;
    target.cluster_barrier = true;
    target.bar_type = base == "UCGABAR_ARV" ? ARRIVE : SYNC;
  } else if (base == "BAR") {
    target.op = BARRIER_OP;
    target.bar_type =
        source.opcode.find(".ARV") != std::string::npos ||
                source.opcode.find(".DEFER_BLOCKING") != std::string::npos
            ? ARRIVE
            : SYNC;
    if (!source.operands.empty() &&
        source.operands[0].kind == operand_kind::kImmediate)
      target.set_bar_id(static_cast<unsigned>(source.operands[0].immediate));
    if (source.operands.size() > 1 &&
        source.operands[1].kind == operand_kind::kImmediate)
      target.set_bar_count(static_cast<unsigned>(source.operands[1].immediate));
  } else if (base == "MEMBAR" || base == "FENCE" || base == "ACQBULK") {
    target.op = MEMORY_BARRIER_OP;
    if (source.opcode == "FENCE.VIEW.ASYNC.S")
      target.set_async_proxy_fence();
  } else if (base == "STAS") {
    // Architectural payload is synchronous; completion uses the common DSM
    // mbarrier transport. No calibrated payload-bandwidth claim is made.
    target.op = MBARRIER_OP;
    inst_t::mbarrier_static_info_t info;
    info.operation = inst_t::mbarrier_static_info_t::MBARRIER_COMPLETE_TX;
    info.per_lane_complete_tx = true;
    target.set_mbarrier_static_info(info);
  } else if (base == "SYNCS") {
    target.op = MBARRIER_OP;
    inst_t::mbarrier_static_info_t info;
    if (source.opcode == "SYNCS.EXCH.64") {
      info.operation = inst_t::mbarrier_static_info_t::MBARRIER_INIT;
    } else if (source.opcode.find(".PHASECHK.") != std::string::npos) {
      info.operation = inst_t::mbarrier_static_info_t::MBARRIER_TRY_WAIT;
      info.nonblocking_query = !has_modifier(source.opcode, "TRYWAIT");
    } else if (source.opcode == "SYNCS.ARRIVE.TRANS64.RED.A0TX") {
      info.operation = inst_t::mbarrier_static_info_t::MBARRIER_COMPLETE_TX;
      info.per_lane_complete_tx = true;
    } else if (source.opcode.find(".ARRIVE.") != std::string::npos) {
      info.operation =
          inst_t::mbarrier_static_info_t::MBARRIER_ARRIVE_EXPECT_TX;
      const bool a1t0 = source.opcode.find(".A1T0") != std::string::npos;
      const bool art0 = source.opcode.find(".ART0") != std::string::npos;
      const bool a0t1 = source.opcode.find(".A0T1") != std::string::npos;
      // The unqualified TRANS64 form performs both halves of
      // mbarrier.arrive.expect_tx: it contributes one arrival and takes the
      // transaction-byte count from its register operand.  A1T0/ART0 are
      // arrival-only forms.  RED.A0T1 remains statically expect-tx-shaped, but
      // the synchronous functional LDGSTS path emits no dynamic effect because
      // that cp.async transaction token has already completed.
      info.arrive = !a0t1;
      info.expect_tx = !a1t0 && !art0;
    } else if (source.opcode.find(".CCTL.IV") != std::string::npos) {
      info.operation = inst_t::mbarrier_static_info_t::MBARRIER_INVAL;
    }
    if (info.operation == inst_t::mbarrier_static_info_t::MBARRIER_INVALID)
      panic("unsupported SASS mbarrier timing projection for opcode " +
            source.opcode);
    target.set_mbarrier_static_info(info);
  } else if (base == "UTMACMDFLUSH") {
    target.op = TENSOR_MEMORY_ACCELERATOR_OP;
    target.latency = profile.cp_async_commit_latency;
    target.initiation_interval = profile.cp_async_commit_initiation;
    inst_t::tma_static_info_t info;
    info.tma_type = inst_t::tma_static_info_t::TMA_BULK_COMMIT;
    target.set_tma_static_info(info);
  } else if (base == "UTMAPF") {
    target.op = TENSOR_MEMORY_ACCELERATOR_OP;
    target.latency = profile.tma_latency;
    target.initiation_interval = profile.tma_initiation;
  } else if (base == "UBLKCP" || base == "UBLKRED") {
    const bool load = source.opcode == "UBLKCP.S.G";
    const bool store = source.opcode == "UBLKCP.G.S" ||
                       source.opcode == "UBLKRED.G.S.ADD.F32.RN";
    if (!load && !store)
      panic("unsupported SASS uniform bulk-copy timing projection for opcode " +
            source.opcode);
    target.op = TENSOR_MEMORY_ACCELERATOR_OP;
    target.latency = profile.tma_latency;
    target.initiation_interval = profile.tma_initiation;
    inst_t::tma_static_info_t info;
    info.tma_type = inst_t::tma_static_info_t::TMA_NORMAL;
    info.dst_space = load ? inst_t::tma_static_info_t::TMA_SHARED_CTA
                          : inst_t::tma_static_info_t::TMA_GLOBAL;
    info.src_space = load ? inst_t::tma_static_info_t::TMA_GLOBAL
                          : inst_t::tma_static_info_t::TMA_SHARED_CTA;
    target.set_tma_static_info(info);
  } else if (base == "UTMALDG" || base == "UTMASTG") {
    const unsigned dimension = tensor_dimension(source.opcode);
    if (dimension == 0)
      panic("unsupported SASS tensor TMA dimension for opcode " +
            source.opcode);
    target.op = TENSOR_MEMORY_ACCELERATOR_OP;
    target.latency = profile.tma_latency;
    target.initiation_interval = profile.tma_initiation;
    inst_t::tma_static_info_t info;
    info.tma_type = inst_t::tma_static_info_t::TMA_TENSOR;
    info.tensor_dim = dimension;
    info.tensor_gather4 = has_modifier(source.opcode, "GATHER4");
    info.multicast_cluster = has_modifier(source.opcode, "MULTICAST");
    info.dst_space = base == "UTMALDG"
                         ? inst_t::tma_static_info_t::TMA_SHARED_CTA
                         : inst_t::tma_static_info_t::TMA_GLOBAL;
    info.src_space = base == "UTMALDG"
                         ? inst_t::tma_static_info_t::TMA_GLOBAL
                         : inst_t::tma_static_info_t::TMA_SHARED_CTA;
    target.set_tma_static_info(info);
  } else if (source.opcode == "UVIRTCOUNT.DEALLOC.SMPOOL" || base == "ERRBAR" ||
             source.opcode == "B2R.RESULT" || base == "CGAERRBAR" ||
             base == "NOP" || base == "PREEXIT" || base == "NANOSLEEP" ||
             base == "S2R" || base == "S2UR" || base == "CS2R" ||
             base == "CS2UR" || base == "MOV" || base == "MOVM" ||
             base == "IMAD" || base == "IADD3" || base == "ISETP" ||
             base == "LOP3" || base == "SHF" || base == "PRMT" ||
             base == "SEL" || base == "PLOP3" || base == "VOTE" ||
             base == "LEA" || base == "IABS" || base == "FLO" ||
             base == "POPC" || base == "BREV" || base == "UBREV" ||
             base == "UFLO" || base == "UIADD3" || base == "UIMAD" ||
             base == "UISETP" || base == "UFSETP" || base == "UFSEL" ||
             base == "ULEA" || base == "ULOP3" || base == "UPLOP3" ||
             base == "UMOV" || base == "UPRMT" || base == "USEL" ||
             base == "USHF" || base == "R2UR" || base == "UP2UR" ||
             base == "R2P" || base == "P2R" || base == "LEPC" ||
             base == "ELECT" || base == "VOTEU" || base == "VIMNMX" ||
             base == "VIMNMX3" || base == "UVIMNMX" || base == "IADD" ||
             base == "VIADD" || base == "VIADDMNMX" || base == "SGXT" ||
             base == "USGXT" || base == "SHFL" ||
             source.opcode == "MATCH.ANY" || base == "REDUX" ||
             base == "CREDUX" || source.opcode == "BPT.TRAP" ||
             base == "DEPBAR" || base == "CCTL" || base == "UTMACCTL" ||
             base == "USETMAXREG" || source.opcode == "WARPGROUP.ARRIVE" ||
             base == "YIELD") {
    // Default integer/ALU classification above is intentional.
  } else {
    panic("unsupported SASS timing projection for opcode " + source.opcode);
  }

  if (profile.fp32_aux_paths &&
      (source.opcode == "F2FP.BF16.F32.PACK_AB" || base == "FSETP")) {
    target.op = ALU_OP;
    target.op_pipe = INTP__OP;
    target.latency = profile.integer_latency[0];
    target.initiation_interval = profile.integer_initiation[0];
  } else if (profile.fp32_aux_paths && (base == "I2F" || base == "F2I") &&
             (has_modifier(source.opcode, "U32") ||
              has_modifier(source.opcode, "S32")) &&
             !has_modifier(source.opcode, "F64")) {
    target.op = SFU_OP;
    target.op_pipe = SFU__OP;
    target.latency = profile.sfu_latency;
    target.initiation_interval = profile.sfu_initiation;
    target.set_mio_client();
  }

  if ((uniform_arithmetic || uniform_data_movement) &&
      profile.uniform_unit_index >= 0) {
    target.op =
        static_cast<op_type>(SPEC_UNIT_START_ID + profile.uniform_unit_index);
    target.op_pipe = SPECIALIZED__OP;
    target.latency = profile.uniform_latency;
    target.initiation_interval = profile.uniform_initiation;
  }
  if (base == "IMAD" && profile.imad_on_sp) {
    target.op = SP_OP;
    target.op_pipe = SP__OP;
    // Operand/power classification remains integer; functional ISA is
    // unchanged.
  }
  if (measured_register_wide_multiply(source) &&
      profile.imad_wide_initiation != 0)
    target.initiation_interval = profile.imad_wide_initiation;
}

} // namespace projection_detail
} // namespace sass
} // namespace flash_gpgpu_sim
