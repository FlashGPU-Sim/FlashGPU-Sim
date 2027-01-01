#include "../../tcgen05/copy.h"
#include "tmem_internal.h"
#include <utility>
namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
namespace {
step_result copy_shared(const instruction &inst, warp_state &state,
                        execution_context &context) {
  if (!any_lane_executes(inst, state)) {
    advance(inst, state);
    return {step_status::kAdvanced, {}};
  }
  if (!context.cta || !context.memory || !has_typed_operands(inst, 2))
    return unsupported(inst, "TMEM copy requires CTA memory and two operands");
  uint32_t base;
  operand source;
  if (!tmem_address(inst.operands[0], state, base) ||
      !wrapped_uniform(inst.operands[1], "gdesc", source) ||
      source.index + 1 >= kUniformRegisters)
    return unsupported(inst, "invalid TMEM copy operands");
  auto shape = tcgen05_copy_shape::warpx4;
  const bool paired = inst.opcode.find(".2CTA") != std::string::npos;
  std::string opcode = inst.opcode;
  unsigned bits = 8;
  for (const auto &format :
       {std::make_pair(".U4x16P64", 4u), std::make_pair(".U6x16P32", 6u)}) {
    const std::string suffix = format.first;
    if (opcode.size() >= suffix.size() &&
        opcode.compare(opcode.size() - suffix.size(), suffix.size(), suffix) ==
            0) {
      bits = format.second;
      opcode.resize(opcode.size() - suffix.size());
    }
  }
  if (paired)
    opcode.erase(opcode.find(".2CTA"), 5);
  if (opcode == "UTCCP.T.S")
    shape = tcgen05_copy_shape::rows128_bits256;
  else if (opcode == "UTCCP.T.S.128dp128bit")
    shape = tcgen05_copy_shape::rows128_bits128;
  else if (opcode == "UTCCP.T.S.2x64dp128bit_lw02_lw13")
    shape = tcgen05_copy_shape::warpx2_02_13;
  else if (opcode == "UTCCP.T.S.2x64dp128bit_lw01_lw23")
    shape = tcgen05_copy_shape::warpx2_01_23;
  else if (opcode == "UTCCP.T.S.4dp256bit")
    shape = tcgen05_copy_shape::rows4_bits256;
  else if (opcode != "UTCCP.T.S.4x32dp128bit")
    return unsupported(inst, "unsupported TMEM copy shape");
  std::vector<uint32_t> addresses;
  if (!tcgen05_copy_addresses(read_uniform_register_pair(state, source.index),
                              shape, addresses))
    return unsupported(inst, "unsupported TMEM copy descriptor");
  const unsigned width = tcgen05_copy_words(shape);
  const unsigned rows = tcgen05_copy_rows(shape);
  if (!tcgen05_copy_destination_valid(base, shape))
    return unsupported(inst, "unaligned TMEM copy");
  const unsigned first = context.cga_cta_id & ~1u;
  if (paired && (!context.cluster || context.cluster->ctas.size() < first + 2 ||
                 context.cluster->memories.size() < first + 2))
    return unsupported(inst, "paired copy requires two resident CTAs");
  const unsigned count = paired ? 2 : 1;
  functional_tcgen_state *targets[2] = {};
  std::vector<uint32_t> images[2];
  for (unsigned rank = 0; rank < count; ++rank) {
    auto *cta = paired ? context.cluster->ctas[first + rank] : context.cta;
    auto *mem =
        paired ? context.cluster->memories[first + rank] : context.memory;
    if (!cta || !cta->tcgen || !mem)
      return unsupported(inst, "TMEM copy requires live peer storage");
    targets[rank] = cta->tcgen.get();
    for (unsigned row = 0; row < rows; ++row)
      if (!targets[rank]->contains(tcgen05_copy_row_address(base, shape, row),
                                   width))
        return unsupported(inst, "TMEM copy exceeds a live allocation");
    images[rank].resize(addresses.size());
    for (unsigned i = 0; i < addresses.size(); ++i)
      if (!mem->read(memory_space::kShared, addresses[i], &images[rank][i], 4))
        return memory_fault(inst, memory_space::kShared, addresses[i], 4);
    if (!tcgen05_copy_decompress(images[rank], bits))
      return unsupported(inst, "malformed TMEM copy decompression atom");
  }
  // Validate and gather both halves before publishing either image.
  for (unsigned rank = 0; rank < count; ++rank)
    tcgen05_write_copy(targets[rank]->memory, {0, 0}, base, shape,
                       images[rank]);
  advance(inst, state);
  return {step_status::kAdvanced, {}};
}

} // namespace
void register_tmem_copy_semantics(frontend &target) {
  for (const char *group : {"", ".2CTA"})
    for (const char *shape :
         {"", ".128dp128bit", ".4dp256bit", ".2x64dp128bit_lw02_lw13",
          ".2x64dp128bit_lw01_lw23", ".4x32dp128bit"})
      for (const char *format : {"", ".U4x16P64", ".U6x16P32"})
        target.register_semantics(
            std::string("UTCCP.T.S") + group + shape + format, copy_shared);
}
} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
