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
using namespace projection_detail;

bool uses_shared_atomic_timing_proxy(const instruction &source) {
  return source.opcode == "ATOMS.ADD" || source.opcode == "ATOMS.OR" ||
         source.opcode == "ATOMS.AND" || source.opcode == "ATOMS.XOR" ||
         source.opcode == "ATOMS.EXCH" || source.opcode == "ATOMS.POPC.INC.32";
}

void project_mbarrier_effects(const execution_context &context,
                              warp_inst_t &target) {
  target.reset_mbarrier_info();
  target.native_mbarrier_initializations.clear();
  for (const auto &initial : context.imported_mbarriers) {
    warp_inst_t::native_mbarrier_initialization_t info;
    info.bar_id = initial.address;
    info.bar_count = initial.count;
    info.bar_parity = initial.parity;
    info.target_cta_rank = initial.target_cta_rank;
    target.native_mbarrier_initializations.push_back(info);
  }
  const auto &static_info = target.get_mbarrier_static_info();
  for (unsigned lane = 0; lane < kWarpLanes; ++lane) {
    const auto &effect = context.mbarrier_effects[lane];
    if (!effect.valid)
      continue;
    inst_t::mbarrier_info_t info;
    info.bar_id = effect.address;
    info.bar_count = effect.count;
    info.bar_parity = effect.parity;
    info.tcgen_multicast_mask = effect.multicast_mask;
    // Plain PHASECHK is a zero-suspension query. Explicit PTX time hints lower
    // to separate control instructions; do not invent a hint on TRYWAIT.
    if (static_info.nonblocking_query) {
      info.bar_has_time_hint = true;
      info.bar_time_hint_ns = 0;
    }
    target.set_mbarrier_info(lane, info);
  }
}

timing_instruction::timing_instruction(const instruction &source,
                                       const timing_profile &profile)
    : warp_inst_t(), native_opcode_(source.opcode) {
  initialize(source, profile);
}

timing_instruction::timing_instruction(const instruction &source,
                                       const core_config &config,
                                       const timing_profile &profile)
    : warp_inst_t(&config), native_opcode_(source.opcode) {
  initialize(source, profile);
}

void timing_instruction::initialize(const instruction &native,
                                    const timing_profile &profile) {
  instruction source = native;
  unsigned byte_selector = 0;
  if ((base_opcode(source.opcode) == "LDG" &&
       !normalize_ldg_operands(source)) ||
      (base_opcode(source.opcode) == "STG" &&
       !normalize_stg_operands(source)) ||
      (source.opcode == "R2P" &&
       !normalize_r2p_operands(source, byte_selector)))
    panic("Invalid SASS operand normalization at PC " +
          std::to_string(source.pc));
  if (source.opcode == "F2FP.BF16.E4M3.UNPACK_B" ||
      source.opcode == "F2FP.BF16.E2M1.UNPACK_B") {
    scaled_unpack_operands decoded;
    if (!decode_scaled_unpack(source, decoded))
      panic("Invalid scaled unpack operands at PC " +
            std::to_string(source.pc));
    source.operands = {source.operands[0], decoded.payload, decoded.scale};
    source.operands_structured = true;
  }
  // Wide comparisons omit pair-width suffixes in nvdisasm operands.
  // Both words must participate in scoreboard and register-file dependencies.
  const auto base = base_opcode(source.opcode);
  mixed_scalar_opcode mixed;
  const bool mixed_scalar = decode_mixed_scalar_opcode(source.opcode, mixed);
  if (mixed_scalar || source.opcode == "F2FP.BF16.E8.UNPACK_B" ||
      source.opcode == "F2FP.F16.E4M3.UNPACK_B") {
    const unsigned count = mixed_scalar ? (mixed.fused ? 4 : 3) : 2;
    if (source.operands.size() != count)
      panic("Invalid halfword instruction operand count");
    for (unsigned i = 1; i <= (count == 4 ? 2u : 1u); ++i) {
      operand value;
      unsigned shift;
      if (!(mixed_scalar
                ? decode_mixed_half_source(source.operands[i], value, shift)
                : decode_halfword_source(source.operands[i], value, shift)))
        panic("Invalid halfword instruction source");
      source.operands[i] = value;
    }
    source.operands_structured = std::all_of(
        source.operands.begin(), source.operands.end(),
        [](const operand &o) { return o.kind != operand_kind::kOpaque; });
  }
  if (source.opcode == "FFMA2" || source.opcode == "FADD2" ||
      source.opcode == "FMUL2" || source.opcode == "FFMA2.FTZ" ||
      source.opcode == "FADD2.FTZ" || source.opcode == "FMUL2.FTZ") {
    const unsigned expected = base == "FFMA2" ? 4 : 3;
    if (source.operands.size() != expected ||
        source.operands[0].kind != operand_kind::kRegister ||
        source.operands[0].index >= kZeroRegister - 1)
      panic("invalid FP32x2 timing operands");
    source.operands[0].wide = true;
    for (unsigned i = 1; i < expected; ++i) {
      fp32x2_source decoded;
      if (!decode_fp32x2_source(source.operands[i].text, decoded))
        panic("invalid FP32x2 timing source");
      decoded.value.wide = decoded.paired;
      source.operands[i] = decoded.value;
    }
    source.operands_structured = true;
  }

  if ((base == "ISETP" || base == "UISETP") &&
      (source.opcode.find(".U64.") != std::string::npos ||
       source.opcode.find(".S64.") != std::string::npos) &&
      source.operands.size() >= 4) {
    for (unsigned i : {2u, 3u}) {
      auto &value = source.operands[i];
      if ((value.kind == operand_kind::kRegister ||
           value.kind == operand_kind::kUniformRegister) &&
          canonical_register(value.kind, value.index) != 0)
        value.wide = true;
    }
  }
  if (source.opcode == "F2I.U64.TRUNC" && !source.operands.empty() &&
      canonical_register(source.operands[0].kind, source.operands[0].index) !=
          0)
    source.operands[0].wide = true;
  const bool resolved_symbol_call =
      source.opcode == "CALL.REL.NOINC" && source.operands.size() == 1 &&
      std::any_of(source.attributes.begin(), source.attributes.end(),
                  [](const instruction_attribute &attribute) {
                    return attribute.name == "target-pc" &&
                           !attribute.value.empty();
                  });
  const bool register_symbol_return =
      source.opcode == "RET.REL.NODEC" && source.operands.size() == 2 &&
      source.operands[0].kind == operand_kind::kRegister;
  if (!source.decoded || (!source.operands_structured &&
                          !resolved_symbol_call && !register_symbol_return))
    panic("SASS timing projection requires decoded, "
          "structured operands at PC " +
          std::to_string(source.pc));

  pc = source.pc;
  isize = kInstructionBytes;
  native_text_.clear();
  if (!source.predicate_text.empty()) {
    native_text_ += source.predicate_text;
    native_text_ += ' ';
  }
  native_text_ += source.opcode;
  if (!source.operand_text.empty()) {
    native_text_ += ' ';
    native_text_ += source.operand_text;
  }
  set_physical_shared_transactions();
  classify(source, profile, *this);
  populate_registers(source, *this);
  populate_register_file_sources(source, *this);
  populate_register_file_destinations(source, *this);

  inst_t::dependency_control_t dependency;
  dependency.stall_cycles = source.control.stall;
  if (measured_register_wide_multiply(source)) {
    if (profile.imad_wide_min_issue_interval > 255u)
      panic(
          "IMAD.WIDE issue interval exceeds dependency-control representation");
    dependency.stall_cycles = std::max<unsigned>(
        dependency.stall_cycles, profile.imad_wide_min_issue_interval);
    set_native_result_visibility_latency(profile.imad_wide_result_latency);
  }
  dependency.yield = source.control.yield_flag;
  dependency.write_barrier = source.control.write_barrier;
  dependency.read_barrier = source.control.read_barrier;
  dependency.wait_mask = source.control.wait_mask;
  dependency.reuse_mask = source.control.reuse_mask;
  set_dependency_control(dependency);
  m_decoded = true;
}

void timing_instruction::print_insn(FILE *fp) const {
  std::fprintf(fp, " [SASS %s @ pc=0x%04llx] ", native_text_.c_str(),
               static_cast<unsigned long long>(pc));
}

} // namespace sass
} // namespace flash_gpgpu_sim
