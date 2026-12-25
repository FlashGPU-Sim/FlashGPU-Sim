#include <gtest/gtest.h>
#include "abstract_hardware_model.h"

TEST(Tcgen05DynamicMetadata, UnusedInstructionsHaveDefaultMetadata) {
  inst_t instruction;
  for (unsigned lane = 0; lane < MAX_WARP_SIZE; ++lane) {
    EXPECT_EQ(instruction.get_tcgen05_dyn_info(lane).mma_work, 0u);
    EXPECT_EQ(instruction.get_tcgen05_dyn_info(lane).mma.group, 1u);
  }
}

TEST(Tcgen05DynamicMetadata, CopiesRemainIndependentAcrossReuseAndReset) {
  inst_t decoded;
  inst_t::tcgen05_dyn_info_t first;
  first.mma_work = 4096;
  first.mma.n = 64;
  first.mma.shared_bytes[1][1] = 128;
  decoded.set_tcgen05_dyn_info(31, first);
  inst_t in_flight = decoded;
  first.mma_work = 8192;
  decoded.set_tcgen05_dyn_info(31, first);
  EXPECT_EQ(in_flight.get_tcgen05_dyn_info(31).mma_work, 4096u);
  EXPECT_EQ(in_flight.get_tcgen05_dyn_info(31).mma.shared_bytes[1][1], 128u);
  decoded.reset_tcgen05_dyn_info();
  EXPECT_EQ(decoded.get_tcgen05_dyn_info(31).mma_work, 0u);
  decoded.set_tcgen05_dyn_info(0, first);
  EXPECT_EQ(decoded.get_tcgen05_dyn_info(31).mma.n, 0u);
  EXPECT_EQ(decoded.get_tcgen05_dyn_info(0).mma_work, 8192u);
  EXPECT_EQ(in_flight.get_tcgen05_dyn_info(31).mma.n, 64u);
  in_flight = decoded;
  decoded.reset_tcgen05_dyn_info();
  EXPECT_EQ(in_flight.get_tcgen05_dyn_info(0).mma_work, 8192u);
  in_flight = decoded;
  EXPECT_EQ(in_flight.get_tcgen05_dyn_info(0).mma_work, 0u);
}
