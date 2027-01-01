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
void append_unique(std::vector<unsigned> &registers, unsigned value) {
  if (value == 0 ||
      std::find(registers.begin(), registers.end(), value) != registers.end())
    return;
  registers.push_back(value);
}

void append_register(std::vector<unsigned> &registers, operand_kind kind,
                     unsigned index, bool wide) {
  append_unique(registers, canonical_register(kind, index));
  if (wide && (kind == operand_kind::kRegister ||
               kind == operand_kind::kUniformRegister))
    append_unique(registers, canonical_register(kind, index + 1));
}

void append_address_expression(std::vector<unsigned> &registers,
                               const address_expression &address) {
  for (const address_term &term : address.terms) {
    if (term.kind == address_term_kind::kRegister)
      append_register(registers, operand_kind::kRegister, term.index,
                      term.wide);
    else if (term.kind == address_term_kind::kUniformRegister)
      append_register(registers, operand_kind::kUniformRegister, term.index,
                      term.wide);
  }
}

void append_source_registers(std::vector<unsigned> &registers,
                             const operand &value) {
  switch (value.kind) {
  case operand_kind::kRegister:
  case operand_kind::kUniformRegister:
  case operand_kind::kPredicate:
  case operand_kind::kUniformPredicate:
    append_register(registers, value.kind, value.index, value.wide);
    break;
  case operand_kind::kPredicateRegisterFile:
    for (unsigned predicate = 0; predicate < kTruePredicate; ++predicate)
      append_register(registers, operand_kind::kPredicate, predicate, false);
    break;
  case operand_kind::kUniformPredicateRegisterFile:
    for (unsigned predicate = 0; predicate < kTruePredicate; ++predicate)
      append_register(registers, operand_kind::kUniformPredicate, predicate,
                      false);
    break;
  case operand_kind::kConstantMemory:
    append_address_expression(registers, value.constant_address);
    break;
  case operand_kind::kDescriptorAddress:
    append_register(registers, operand_kind::kUniformRegister,
                    value.descriptor_register, false);
    append_register(registers, operand_kind::kRegister, value.address_register,
                    true);
    break;
  case operand_kind::kTensorMapDescriptor:
  case operand_kind::kGmmaDescriptor:
    append_register(registers, operand_kind::kUniformRegister,
                    value.descriptor_register, false);
    break;
  case operand_kind::kMemoryAddress:
    if (value.has_prefix)
      append_register(registers, value.prefix_kind, value.prefix_index,
                      value.prefix_wide);
    for (const address_expression &address : value.address_groups)
      append_address_expression(registers, address);
    break;
  case operand_kind::kRegisterSet:
    for (unsigned index : value.register_set)
      append_register(registers, operand_kind::kRegister, index, false);
    break;
  default:
    break;
  }
}

bool reads_register_file(const operand &value) {
  std::vector<unsigned> registers;
  append_source_registers(registers, value);
  return !registers.empty();
}

bool has_destination(const std::string &base) {
  return base != "UMEMSETS" && base != "UREDGR" && base != "REDG" &&
         base != "ST" && base != "STG" && base != "STS" && base != "STL" &&
         base != "STSM" && base != "BRA" && base != "BRX" && base != "BSSY" &&
         base != "BSYNC" && base != "BREAK" && base != "BRXU" &&
         base != "WARPSYNC" && base != "CALL" && base != "EXIT" &&
         base != "RET" && base != "NOP" && base != "PREEXIT" &&
         base != "NANOSLEEP" && base != "UGETNEXTWORKID" && base != "YIELD" &&
         base != "BAR" && base != "MEMBAR" && base != "DEPBAR" &&
         base != "CCTL" && base != "UTMACCTL" && base != "UTMACMDFLUSH" &&
         base != "FENCE" && base != "UTMALDG" && base != "UTMASTG" &&
         base != "UTMAREDG" && base != "UTMAPF" && base != "UBLKCP" &&
         base != "UBLKRED" && base != "UTCCP" && base != "UTCHMMA" &&
         base != "UTCQMMA" && base != "UTCOMMA" && base != "UTCIMMA" &&
         base != "UTCBAR" && base != "UTCSHIFT" && base != "STTM" &&
         base != "UVIRTCOUNT" && base != "LDGSTS" && base != "LDGDEPBAR" &&
         base != "STAS";
}

// Native output lists can contain a value and carry/status predicates. Keep
// the split in one place so dependency and physical RF projections agree.
size_t leading_destination_count(const instruction &source) {
  const std::string base = base_opcode(source.opcode);
  const size_t size = source.operands.size();
  if (size == 0 || !has_destination(base))
    return 0;
  if (source.opcode == "B2R.RESULT")
    return size;
  if (base == "LDG" && has_modifier(source.opcode, "256"))
    return 2;
  if (base == "SHFL" || base == "PLOP3" || base == "UPLOP3" ||
      base == "ISETP" || base == "UISETP" || base == "FSETP" ||
      base == "UFSETP")
    return std::min<size_t>(2, size);
  if (((base == "LOP3" || base == "ULOP3") && size == 7) ||
      ((base == "R2UR" || base == "VOTE" || base == "VOTEU" ||
        base == "ELECT") &&
       size == 3) ||
      ((source.opcode == "LEA" || source.opcode == "ULEA") && size == 5) ||
      ((source.opcode == "LEA.HI" || source.opcode == "ULEA.HI") &&
       size == 6) ||
      (base == "ATOMG" && size >= 4))
    return 2;
  if (base == "IADD3" || base == "UIADD3") {
    if (has_modifier(source.opcode, "X"))
      return size == 8 ? 3 : 1;
    if (size >= 4 && size <= 6)
      return size - 3;
  }
  return 1;
}

// Use the same destination width for dependency metadata and physical RF
// writes. CS2R/CS2UR are 64-bit by default; their narrow form is explicit.
unsigned destination_width(const instruction &source) {
  if (base_opcode(source.opcode) == "ATOMG" &&
      has_modifier(source.opcode, "64"))
    return 2;
  const std::string base = base_opcode(source.opcode);
  if (base == "LDG" && has_modifier(source.opcode, "256"))
    return 4; // Two independently located 128-bit register groups.

  if (base == "CS2R" || base == "CS2UR")
    return has_modifier(source.opcode, "32") ? 1 : 2;
  if (has_modifier(source.opcode, "WIDE") ||
      ((base == "MOV" || base == "UMOV" || base == "UIADD3" || base == "IADD" ||
        base == "SEL" || base == "USEL") &&
       has_modifier(source.opcode, "64")))
    return 2;
  if (base == "LD" || base == "LDG" || base == "LDS" || base == "LDL" ||
      base == "LDC" || base == "LDCU" || base == "ULDC")
    return std::max(1u, memory_width(source.opcode) / 4);
  if (!source.operands.empty() && source.operands.front().wide)
    return 2;
  return 1;
}

unsigned combined_destination_width(const instruction &source) {
  return base_opcode(source.opcode) == "LDSM"
             ? matrix_count(source.opcode)
             : std::max(1u, memory_width(source.opcode) / 4);
}

std::array<unsigned, 3> hmma_source_widths(const std::string &opcode) {
  const bool wide =
      has_modifier(opcode, "16816") ||
      (has_modifier(opcode, "1688") && has_modifier(opcode, "TF32"));
  return {{wide ? 4u : 2u, wide ? 2u : 1u, 4u}};
}

// Several native instructions print only the low register of an implicit pair
// or vector. Preserve every word in both dependency and RF-read metadata;
// all words of an operand retain its single logical reuse-cache slot.
unsigned source_width(const instruction &source, size_t index) {
  const std::string base = base_opcode(source.opcode);
  if (base == "ATOMG" && index == 3 && has_modifier(source.opcode, "64"))
    return 2;
  if ((base == "REDG" || base == "UREDGR") && index == 1 &&
      has_modifier(source.opcode, "64"))
    return 2;
  if (base == "STAS" && index == 1)
    return memory_width(source.opcode) / 4;
  if (base == "HMMA" && index >= 1 && index <= 3)
    return hmma_source_widths(source.opcode)[index - 1];
  if (has_modifier(source.opcode, "64") &&
      (((base == "MOV" || base == "UMOV") && index == 1) ||
       ((base == "IADD" || base == "SEL" || base == "USEL") &&
        (index == 1 || index == 2)) ||
       (base == "UIADD3" && index > 0)))
    return 2;
  if ((base == "IMAD" || base == "UIMAD") && index == 3 &&
      (has_modifier(source.opcode, "WIDE") ||
       has_modifier(source.opcode, "HI")))
    return 2;
  if ((base == "ISETP" || base == "UISETP") && (index == 2 || index == 3) &&
      (has_modifier(source.opcode, "U64") ||
       has_modifier(source.opcode, "S64")))
    return 2;
  if (base == "STG" && has_modifier(source.opcode, "256") &&
      (index == 1 || index == 2))
    return 4;
  if ((base == "I2F" || base == "UI2F") && index == 1 &&
      has_modifier(source.opcode, "U64"))
    return 2;
  if ((base == "ST" || base == "STG" || base == "STS" || base == "STL") &&
      index == 1)
    return std::max(1u, memory_width(source.opcode) / 4);
  if (base == "STSM" && index == 1)
    return matrix_count(source.opcode);
  return source.operands[index].wide ? 2 : 1;
}

void append_predicate_mask(std::vector<unsigned> &registers, operand_kind kind,
                           unsigned mask) {
  for (unsigned bit = 0; bit < kTruePredicate; ++bit)
    if (mask & (1u << bit))
      append_register(registers, kind, bit, false);
}

void append_instruction_source(std::vector<unsigned> &registers,
                               const instruction &source, size_t index) {
  const operand &value = source.operands[index];
  if (source.opcode == "UP2UR" && index == 1 && source.operands.size() == 4 &&
      value.kind == operand_kind::kUniformPredicateRegisterFile) {
    append_predicate_mask(registers, operand_kind::kUniformPredicate,
                          source.operands[3].immediate);
    return;
  }
  if (value.kind != operand_kind::kRegister &&
      value.kind != operand_kind::kUniformRegister) {
    append_source_registers(registers, value);
    return;
  }
  // RZ/URZ supplies zero for the entire pair/vector, not a fictitious register
  // after the architectural zero register.
  if (canonical_register(value.kind, value.index) == 0)
    return;
  for (unsigned word = 0; word < source_width(source, index); ++word)
    append_register(registers, value.kind, value.index + word, false);
}

} // namespace

void populate_registers(const instruction &source, timing_instruction &target) {
  const std::string base = base_opcode(source.opcode);
  std::vector<unsigned> destinations;
  std::vector<unsigned> sources;
  size_t source_begin = 0;
  unsigned logical_source_operands = 0;
  unsigned logical_register_operands = 0;

  if (source.operands_structured && !source.operands.empty() &&
      base == "LDTM") {
    const auto &dst = source.operands[0];
    for (unsigned word = 0; word < tmem_transfer_words(source.opcode); ++word)
      append_register(destinations, dst.kind, dst.index + word, false);
    source_begin = 1;
  } else if (source.operands_structured && source.operands.size() == 3 &&
             base == "UTCATOMSWS") {
    append_source_registers(destinations, source.operands[0]);
    append_source_registers(destinations, source.operands[1]);
    source_begin = 2;
  } else if (source.operands_structured && !source.operands.empty() &&
             (base == "LDS" || base == "LDL" || base == "LDSM" ||
              base == "SYNCS" || base == "ATOMS") &&
             source.operands.front().kind == operand_kind::kMemoryAddress &&
             source.operands.front().has_prefix) {
    const operand &combined = source.operands.front();
    const unsigned width = combined_destination_width(source);
    append_register(destinations, combined.prefix_kind, combined.prefix_index,
                    width > 1);
    if (width > 2)
      for (unsigned word = 2; word < width; ++word)
        append_register(destinations, combined.prefix_kind,
                        combined.prefix_index + word, false);
    for (const address_expression &address : combined.address_groups)
      append_address_expression(sources, address);
    source_begin = 1;
    ++logical_source_operands;
    if (!sources.empty())
      ++logical_register_operands;
  } else if (source.operands_structured && !source.operands.empty() &&
             base == "HMMA") {
    if (source.operands.size() != 4)
      panic("HMMA timing projection requires four operands");
    const operand &destination = source.operands.front();
    append_register(destinations, destination.kind, destination.index, true);
    append_register(destinations, destination.kind, destination.index + 2,
                    true);
    source_begin = 1;
    const auto widths = hmma_source_widths(source.opcode);
    for (size_t index = source_begin; index < source.operands.size(); ++index) {
      const operand &value = source.operands[index];
      const unsigned width = widths[index - source_begin];
      if (canonical_register(value.kind, value.index) != 0)
        for (unsigned word = 0; word < width; ++word)
          append_register(sources, value.kind, value.index + word, false);
      ++logical_source_operands;
      if (reads_register_file(value))
        ++logical_register_operands;
    }
    source_begin = source.operands.size();
  } else if (source.operands_structured && source.operands.size() >= 3 &&
             base == "ATOMG") {
    // nvdisasm prints an auxiliary predicate before the returned-old-value
    // destination. Descriptor forms therefore use operand 1 as the actual
    // register destination and operands 2+ as address/value sources. The
    // compact discarded-result form combines RZ with its address in operand
    // 1 and has no architectural destination.
    if (source.operands.size() >= 4) {
      append_source_registers(destinations, source.operands[1]);
      const auto &output = source.operands[1];
      if (output.kind == operand_kind::kRegister &&
          output.index != kZeroRegister)
        for (unsigned word = 1; word < destination_width(source); ++word)
          append_register(destinations, output.kind, output.index + word,
                          false);
      source_begin = 2;
    } else {
      source_begin = 1;
    }
  } else if (source.operands_structured && !source.operands.empty() &&
             base == "BRXU" &&
             source.operands[0].kind == operand_kind::kUniformRegister) {
    append_register(sources, source.operands[0].kind, source.operands[0].index,
                    true);
    source_begin = 1;
    ++logical_source_operands;
    ++logical_register_operands;
  } else if (source.operands_structured && !source.operands.empty() &&
             has_destination(base)) {
    source_begin = leading_destination_count(source);
    for (size_t index = 0; index < source_begin; ++index) {
      const operand &destination = source.operands[index];
      if (source.opcode == "R2P" &&
          destination.kind == operand_kind::kPredicateRegisterFile)
        append_predicate_mask(destinations, operand_kind::kPredicate,
                              source.operands[2].immediate);
      else
        append_source_registers(destinations, destination);
      if ((destination.kind == operand_kind::kRegister ||
           destination.kind == operand_kind::kUniformRegister) &&
          canonical_register(destination.kind, destination.index) != 0) {
        for (unsigned word = 1; word < destination_width(source); ++word)
          append_register(destinations, destination.kind,
                          destination.index + word, false);
      }
    }
  }

  if ((base == "UTMALDG" || base == "UTMAPF") &&
      has_modifier(source.opcode, "GATHER4")) {
    const bool prefetch = base == "UTMAPF";
    const unsigned words = prefetch ? 5 : 7;
    tma_load_operands decoded;
    if (!decode_tma_load_operands(source, words,
                                  has_modifier(source.opcode, "MULTICAST"),
                                  !prefetch, decoded))
      panic("Invalid gather4 register spans for " + source.opcode);
    for (unsigned word = 0; word < words; ++word)
      append_register(sources, operand_kind::kUniformRegister,
                      decoded.state_base + word, false);
    append_register(sources, operand_kind::kUniformRegister, decoded.map_base,
                    true);
    source_begin = decoded.extra_begin;
    logical_source_operands += 2;
    logical_register_operands += 2;
    if (decoded.cache_descriptor) {
      // Tensor-map address qualifiers are also 64-bit UR pairs.
      append_register(sources, operand_kind::kUniformRegister,
                      decoded.cache_descriptor->descriptor_register, true);
    }
  }

  for (size_t index = source_begin; index < source.operands.size(); ++index) {
    append_instruction_source(sources, source, index);
    if (base == "UBLKCP" || base == "UBLKRED") {
      const auto &value = source.operands[index];
      // A load's first pair holds shared destination + mbarrier; its second
      // pair is the global pointer. Stores/reductions have only the first pair.
      for (size_t group = 0; group < value.address_groups.size(); ++group) {
        if (source.opcode != "UBLKCP.S.G" && group != 0)
          continue;
        for (const auto &term : value.address_groups[group].terms)
          if (term.kind == address_term_kind::kUniformRegister &&
              term.index != kZeroUniformRegister)
            append_register(sources, operand_kind::kUniformRegister,
                            term.index + 1, false);
      }
      if (value.kind == operand_kind::kTensorMapDescriptor &&
          value.descriptor_register != kZeroUniformRegister)
        append_register(sources, operand_kind::kUniformRegister,
                        value.descriptor_register + 1, false);
    }
    if (base == "UREDGR") {
      for (const auto &group : source.operands[index].address_groups)
        for (const auto &term : group.terms)
          if (term.kind == address_term_kind::kUniformRegister &&
              term.index != kZeroUniformRegister)
            append_register(sources, operand_kind::kUniformRegister,
                            term.index + 1, false);
    }
    if ((base == "UTCCP" || base == "UTCHMMA" || base == "UTCQMMA" ||
         base == "UTCOMMA" || base == "UTCIMMA") &&
        source.operands[index].kind == operand_kind::kGmmaDescriptor &&
        source.operands[index].descriptor_register != kZeroUniformRegister)
      append_register(sources, operand_kind::kUniformRegister,
                      source.operands[index].descriptor_register + 1, false);
    // Dense MMA's optional mask is an implicit group of four words per CTA.
    // A trailing scale-input-d immediate is independent of this mask. Use
    // the operand type, so an unmasked scaled MMA's predicate is not a UR span.
    if ((base == "UTCHMMA" || base == "UTCQMMA" || base == "UTCIMMA") &&
        index == 5 &&
        source.operands[index].kind == operand_kind::kUniformRegister) {
      const auto &mask = source.operands[index];
      const unsigned words = has_modifier(source.opcode, "WS")     ? 2
                             : has_modifier(source.opcode, "2CTA") ? 8
                                                                   : 4;
      if (mask.kind != operand_kind::kUniformRegister ||
          (mask.index != kZeroUniformRegister &&
           mask.index + words > kZeroUniformRegister))
        panic("Invalid MMA output-lane mask register span");
      if (mask.index != kZeroUniformRegister)
        for (unsigned word = 1; word < words; ++word)
          append_register(sources, operand_kind::kUniformRegister,
                          mask.index + word, false);
    }
    // Block-scaled MMA encodes SFA/SFB as an implicit uniform-register pair.
    if ((base == "UTCQMMA" || base == "UTCOMMA") && index == 5)
      for (const auto &group : source.operands[index].address_groups)
        for (const auto &term : group.terms)
          if (term.kind == address_term_kind::kUniformRegister &&
              term.index != kZeroUniformRegister)
            append_register(sources, operand_kind::kUniformRegister,
                            term.index + 1, false);
    if (base == "STAS" && index == 1 &&
        source.operands[index].index != kZeroRegister)
      for (unsigned word = 1; word < memory_width(source.opcode) / 4; ++word)
        append_register(sources, operand_kind::kRegister,
                        source.operands[index].index + word, false);
    if (base == "STTM" && index == 1 &&
        source.operands[index].index != kZeroRegister)
      for (unsigned word = 1; word < tmem_transfer_words(source.opcode); ++word)
        append_register(sources, operand_kind::kRegister,
                        source.operands[index].index + word, false);

    ++logical_source_operands;
    if (reads_register_file(source.operands[index]))
      ++logical_register_operands;
  }
  // P2R's predicate file is implicit in the supported three-operand form.
  if (base == "P2R" && source.operands.size() == 3) {
    append_predicate_mask(sources, operand_kind::kPredicate,
                          source.operands[2].immediate);
    if (source.operands[2].immediate != 0)
      ++logical_source_operands;
  }
  // R2UR.OR accumulates status into its predicate destination.
  if (source.opcode == "R2UR.OR" && source.operands.size() == 3) {
    append_source_registers(sources, source.operands[0]);
    ++logical_source_operands;
    if (reads_register_file(source.operands[0]))
      ++logical_register_operands;
  }
  if (source.has_guard) {
    append_source_registers(sources, source.guard);
    ++logical_source_operands;
    if (reads_register_file(source.guard))
      ++logical_register_operands;
  }
  if (source.has_auxiliary_predicate &&
      !(base == "P2R" && source.auxiliary_predicate.kind ==
                             operand_kind::kPredicateRegisterFile)) {
    append_source_registers(sources, source.auxiliary_predicate);
    ++logical_source_operands;
    if (reads_register_file(source.auxiliary_predicate))
      ++logical_register_operands;
  }

  for (size_t index = 0; index < destinations.size(); ++index) {
    if (index < std::size(target.out))
      target.out[index] = destinations[index];
    else
      target.extra_out.push_back(destinations[index]);
    if (index < std::size(target.arch_reg.dst))
      target.arch_reg.dst[index] = destinations[index];
  }
  for (size_t index = 0; index < sources.size(); ++index) {
    if (index < std::size(target.in))
      target.in[index] = sources[index];
    else
      target.extra_in.push_back(sources[index]);
    if (index < std::size(target.arch_reg.src))
      target.arch_reg.src[index] = sources[index];
  }
  target.outcount = std::min(destinations.size(), std::size(target.out));
  target.incount = std::min(sources.size(), std::size(target.in));
  target.set_num_regs(logical_register_operands);
  target.set_num_operands(logical_source_operands);
}

void append_register_file_operand(timing_instruction &target,
                                  const operand &value, unsigned slot,
                                  unsigned width = 0) {
  if (value.kind != operand_kind::kRegister)
    return;
  if (value.index == kZeroRegister)
    return;

  if (width == 0)
    width = value.wide ? 2 : 1;
  for (unsigned word = 0; word < width; ++word)
    target.add_register_file_source(value.index + word, slot, value.reuse);
}

// Preserve the logical regular-register source position used by the hardware
// reuse cache.  Positions are compacted over regular SASS operands, including
// RZ but excluding immediates, uniform registers, and predicates.  In
// particular, raw reuse-control bits are not positional across opcode classes;
// nvdisasm's per-operand .reuse annotation is the normalized retain decision.
void populate_register_file_sources(const instruction &source,
                                    timing_instruction &target) {
  if (!source.operands_structured)
    return;

  const size_t source_begin = leading_destination_count(source);

  unsigned regular_slot = 0;
  for (size_t index = source_begin; index < source.operands.size(); ++index) {
    const operand &value = source.operands[index];
    if (value.kind != operand_kind::kRegister)
      continue;

    append_register_file_operand(target, value, regular_slot,
                                 base_opcode(source.opcode) == "STTM"
                                     ? tmem_transfer_words(source.opcode)
                                     : source_width(source, index));
    ++regular_slot;
  }
}

void append_register_file_destination(timing_instruction &target,
                                      operand_kind kind, unsigned index,
                                      unsigned width) {
  if (kind != operand_kind::kRegister || index == kZeroRegister)
    return;
  for (unsigned word = 0; word < width; ++word)
    target.add_register_file_destination(index + word);
}

void populate_register_file_destinations(const instruction &source,
                                         timing_instruction &target) {
  if (!source.operands_structured || source.operands.empty())
    return;

  const std::string base = base_opcode(source.opcode);
  if (!has_destination(base))
    return;

  const operand &destination = source.operands.front();
  if ((base == "LDS" || base == "LDL" || base == "LDSM" || base == "SYNCS" ||
       base == "ATOMS") &&
      destination.kind == operand_kind::kMemoryAddress &&
      destination.has_prefix) {
    const unsigned width = combined_destination_width(source);
    append_register_file_destination(target, destination.prefix_kind,
                                     destination.prefix_index, width);
    return;
  }

  const unsigned width = base == "LDTM"   ? tmem_transfer_words(source.opcode)
                         : base == "HMMA" ? 4
                                          : destination_width(source);
  for (size_t index = 0; index < leading_destination_count(source); ++index) {
    const operand &output = source.operands[index];
    append_register_file_destination(target, output.kind, output.index, width);
  }
}

} // namespace projection_detail
} // namespace sass
} // namespace flash_gpgpu_sim
