#include "tcgen_mma_internal.h"
namespace flash_gpgpu_sim {
namespace sass {
namespace functional_detail {
void register_tcgen_mma_semantics(frontend &target) {
  for (const char *opcode :
       {"UTCHMMA.ASHIFT", "UTCHMMA.2CTA.ASHIFT", "UTCQMMA.ASHIFT",
        "UTCQMMA.2CTA.ASHIFT", "UTCIMMA.ASHIFT", "UTCIMMA.2CTA.ASHIFT"})
    target.register_semantics(opcode, half_mma);
  target.register_semantics("UTCIMMA", half_mma);
  target.register_semantics("UTCIMMA.2CTA", half_mma);
  target.register_semantics("UTCHMMA", half_mma);
  target.register_semantics("UTCHMMA.2CTA", half_mma);
  target.register_semantics("UTCHMMA.WS", half_mma);
  target.register_semantics("UTCQMMA.WS", half_mma);
  target.register_semantics("UTCIMMA.WS", half_mma);
  target.register_semantics("UTCQMMA", mixed_mma);
  target.register_semantics("UTCQMMA.2CTA", mixed_mma);
  target.register_semantics("UTCOMMA", fp4_mma);
  target.register_semantics("UTCOMMA.2CTA", fp4_mma);
  target.register_semantics("UTCOMMA.4X", fp4_mma);
  target.register_semantics("UTCOMMA.2CTA.4X", fp4_mma);
}
} // namespace functional_detail
} // namespace sass
} // namespace flash_gpgpu_sim
