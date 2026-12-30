#ifndef FLASH_GPGPU_SIM_SASS_PROJECTION_INTERNAL_H_
#define FLASH_GPGPU_SIM_SASS_PROJECTION_INTERNAL_H_

#include "timing_projection.h"

namespace flash_gpgpu_sim {
namespace sass {
// Internal helpers shared by classification, dependency projection and
// assembly. Frontend parsing stays here; execution and service policy stay in
// the backend.
namespace projection_detail {
constexpr unsigned kVectorRegisterBase = 1;
constexpr unsigned kUniformRegisterBase =
    kVectorRegisterBase + kVectorRegisters;
constexpr unsigned kPredicateRegisterBase =
    kUniformRegisterBase + kUniformRegisters;
constexpr unsigned kUniformPredicateRegisterBase =
    kPredicateRegisterBase + kPredicateRegisters;

inline unsigned canonical_register(operand_kind kind, unsigned index) {
  switch (kind) {
  case operand_kind::kRegister:
    return index == kZeroRegister ? 0 : kVectorRegisterBase + index;
  case operand_kind::kUniformRegister:
    return index == kZeroUniformRegister ? 0 : kUniformRegisterBase + index;
  case operand_kind::kPredicate:
    return index == kTruePredicate ? 0 : kPredicateRegisterBase + index;
  case operand_kind::kUniformPredicate:
    return index == kTruePredicate ? 0 : kUniformPredicateRegisterBase + index;
  default:
    return 0;
  }
}

inline std::string base_opcode(const std::string &opcode) {
  const size_t dot = opcode.find('.');
  return opcode.substr(0, dot);
}

inline bool has_modifier(const std::string &opcode, const char *modifier) {
  const std::string needle = std::string(".") + modifier;
  size_t position = opcode.find(needle);
  while (position != std::string::npos) {
    const size_t end = position + needle.size();
    if (end == opcode.size() || opcode[end] == '.')
      return true;
    position = opcode.find(needle, position + 1);
  }
  return false;
}

inline unsigned memory_width(const std::string &opcode) {
  if (has_modifier(opcode, "256"))
    return 32;
  if (has_modifier(opcode, "128"))
    return 16;
  if (has_modifier(opcode, "64"))
    return 8;
  if (has_modifier(opcode, "16") || has_modifier(opcode, "U16"))
    return 2;
  if (has_modifier(opcode, "8") || has_modifier(opcode, "U8") ||
      has_modifier(opcode, "S8"))
    return 1;
  return 4;
}

inline unsigned matrix_count(const std::string &opcode) {
  if (has_modifier(opcode, "4"))
    return 4;
  if (has_modifier(opcode, "2"))
    return 2;
  return 1;
}

inline unsigned tensor_dimension(const std::string &opcode) {
  for (unsigned dimension = 1; dimension <= 5; ++dimension) {
    const std::string modifier = std::to_string(dimension) + "D";
    if (has_modifier(opcode, modifier.c_str()))
      return dimension;
  }
  return 0;
}

// The recovered throughput/chain matrix covers vector-register multiply with
// zero addend. Immediate/uniform multiply and nonzero-addend address forms are
// separate native probes; do not transfer their extra issue hold by opcode
// alone.
inline bool measured_register_wide_multiply(const instruction &source) {
  return base_opcode(source.opcode) == "IMAD" &&
         has_modifier(source.opcode, "WIDE") &&
         has_modifier(source.opcode, "U32") && source.operands.size() == 4 &&
         source.operands[1].kind == operand_kind::kRegister &&
         source.operands[2].kind == operand_kind::kRegister &&
         source.operands[3].kind == operand_kind::kRegister &&
         source.operands[3].index == kZeroRegister;
}

void classify(const instruction &, const timing_profile &,
              timing_instruction &);
void populate_registers(const instruction &, timing_instruction &);
void populate_register_file_sources(const instruction &, timing_instruction &);
void populate_register_file_destinations(const instruction &,
                                         timing_instruction &);
} // namespace projection_detail
} // namespace sass
} // namespace flash_gpgpu_sim

#endif
