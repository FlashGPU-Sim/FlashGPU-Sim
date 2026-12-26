#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05/ldst.h"

#include <set>
#include <utility>

using namespace flash_gpgpu_sim;

namespace {

// Every (lane, reg) pair must name a distinct TMEM cell, and together
// they must cover exactly the shape's rows x columns rectangle: a
// permutation, not a sampling. This is the property an epilogue relies
// on when it stores with one shape and loads with another.
void expect_bijection(tcgen05_ldst_shape_t shape, unsigned num, unsigned rows,
                      unsigned cols) {
  const unsigned regs = tcgen05_ldst_registers(shape, num);
  ASSERT_GT(regs, 0u);
  std::set<std::pair<unsigned, unsigned>> cells;
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned reg = 0; reg < regs; ++reg) {
      const auto c = tcgen05_ldst_coord(shape, lane, reg);
      const unsigned row = c.access * 16 + c.row;
      EXPECT_LT(row, rows);
      EXPECT_LT(c.column, cols);
      EXPECT_TRUE(cells.insert({row, c.column}).second)
          << "duplicate cell lane=" << lane << " reg=" << reg;
    }
  }
  EXPECT_EQ(cells.size(), rows * cols);
}

}  // namespace

TEST(Tcgen05LdstTest, ShapePermutationsAreBijections) {
  expect_bijection(tcgen05_ldst_shape_t::k32x32b, 1, 32, 1);
  expect_bijection(tcgen05_ldst_shape_t::k32x32b, 8, 32, 8);
  expect_bijection(tcgen05_ldst_shape_t::k16x64b, 4, 16, 8);
  expect_bijection(tcgen05_ldst_shape_t::k16x128b, 2, 16, 8);
  expect_bijection(tcgen05_ldst_shape_t::k16x256b, 1, 16, 8);
  expect_bijection(tcgen05_ldst_shape_t::k16x256b, 4, 16, 32);
  expect_bijection(tcgen05_ldst_shape_t::k16x32bx2, 4, 32, 4);
}

TEST(Tcgen05LdstTest, RegisterCountTable) {
  EXPECT_EQ(tcgen05_ldst_registers(tcgen05_ldst_shape_t::k32x32b, 128), 128u);
  EXPECT_EQ(tcgen05_ldst_registers(tcgen05_ldst_shape_t::k16x128b, 64), 128u);
  EXPECT_EQ(tcgen05_ldst_registers(tcgen05_ldst_shape_t::k16x256b, 32), 128u);
  EXPECT_EQ(tcgen05_ldst_registers(tcgen05_ldst_shape_t::k16x256b, 64), 0u);
  EXPECT_EQ(tcgen05_ldst_registers(tcgen05_ldst_shape_t::k16x128b, 128), 0u);
}

TEST(Tcgen05LdstTest, SpotCoordinates) {
  auto c = tcgen05_ldst_coord(tcgen05_ldst_shape_t::k16x64b, 1, 0);
  EXPECT_EQ(c.row, 8u);
  EXPECT_EQ(c.column, 0u);
  c = tcgen05_ldst_coord(tcgen05_ldst_shape_t::k16x128b, 5, 1);
  EXPECT_EQ(c.row, 9u);
  EXPECT_EQ(c.column, 1u);
  c = tcgen05_ldst_coord(tcgen05_ldst_shape_t::k16x32bx2, 17, 3);
  EXPECT_EQ(c.access, 1u);
  EXPECT_EQ(c.row, 1u);
  EXPECT_EQ(c.column, 3u);
}
