#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "../../../libcuda/checkpoint_state.h"
#include "../../../src/cuda-sim/cache_policy_atom.h"

namespace {

using flash_gpgpu_sim::checkpoint_next_state;
using flash_gpgpu_sim::checkpoint_state;
using flash_gpgpu_sim::checkpoint_transition;

float bits_to_float(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

TEST(CheckpointStateTest, LegalCycle) {
  checkpoint_state next = checkpoint_state::checkpointed;
  ASSERT_TRUE(checkpoint_next_state(checkpoint_state::running,
                                    checkpoint_transition::lock, &next));
  EXPECT_EQ(next, checkpoint_state::locked);
  ASSERT_TRUE(checkpoint_next_state(next, checkpoint_transition::checkpoint,
                                    &next));
  EXPECT_EQ(next, checkpoint_state::checkpointed);
  ASSERT_TRUE(
      checkpoint_next_state(next, checkpoint_transition::restore, &next));
  EXPECT_EQ(next, checkpoint_state::locked);
  ASSERT_TRUE(
      checkpoint_next_state(next, checkpoint_transition::unlock, &next));
  EXPECT_EQ(next, checkpoint_state::running);
  // State values are the CUprocessState values.
  EXPECT_EQ(static_cast<int>(checkpoint_state::running), 0);
  EXPECT_EQ(static_cast<int>(checkpoint_state::locked), 1);
  EXPECT_EQ(static_cast<int>(checkpoint_state::checkpointed), 2);
}

TEST(CheckpointStateTest, IllegalTransitionsFailClosed) {
  const checkpoint_state states[] = {checkpoint_state::running,
                                     checkpoint_state::locked,
                                     checkpoint_state::checkpointed};
  const checkpoint_transition transitions[] = {
      checkpoint_transition::lock, checkpoint_transition::checkpoint,
      checkpoint_transition::restore, checkpoint_transition::unlock};
  const bool legal[3][4] = {
      {true, false, false, false},
      {false, true, false, true},
      {false, false, true, false},
  };
  for (int s = 0; s < 3; ++s) {
    for (int t = 0; t < 4; ++t) {
      checkpoint_state next = checkpoint_state::checkpointed;
      EXPECT_EQ(checkpoint_next_state(states[s], transitions[t], &next),
                legal[s][t])
          << "state " << s << " transition " << t;
      if (!legal[s][t]) EXPECT_EQ(next, checkpoint_state::checkpointed);
    }
  }
  EXPECT_FALSE(checkpoint_next_state(checkpoint_state::running,
                                     checkpoint_transition::lock, nullptr));
}

TEST(CheckpointStateTest, ProcessStateGatesNewWork) {
  flash_gpgpu_sim::checkpoint_process_state process;
  EXPECT_TRUE(process.accepts_new_work());
  ASSERT_TRUE(process.apply(checkpoint_transition::lock));
  EXPECT_FALSE(process.accepts_new_work());
  ASSERT_TRUE(process.apply(checkpoint_transition::unlock));
  EXPECT_TRUE(process.accepts_new_work());
  ASSERT_TRUE(process.apply(checkpoint_transition::lock));
  ASSERT_TRUE(process.apply(checkpoint_transition::checkpoint));
  EXPECT_FALSE(process.accepts_new_work());
  EXPECT_FALSE(process.apply(checkpoint_transition::unlock));
  ASSERT_TRUE(process.apply(checkpoint_transition::restore));
  ASSERT_TRUE(process.apply(checkpoint_transition::unlock));
  EXPECT_TRUE(process.accepts_new_work());
}

TEST(CheckpointStateTest, ReservedWordsMustBeZero) {
  uint64_t args[8] = {};
  EXPECT_TRUE(
      flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 0, 8));
  EXPECT_TRUE(
      flash_gpgpu_sim::checkpoint_args_reserved_zero(nullptr, 0, 8));
  args[5] = 1;
  EXPECT_FALSE(
      flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 0, 8));
  EXPECT_TRUE(
      flash_gpgpu_sim::checkpoint_args_reserved_zero(args, 6, 8));
}

TEST(CreatePolicyBitsTest, FractionalEncoding) {
  uint64_t bits = 0;
  ASSERT_TRUE(flash_gpgpu_sim::encode_fractional_policy(
      2 /*evict_last*/, 3 /*evict_unchanged*/, 0.5f, &bits));
  EXPECT_TRUE(flash_gpgpu_sim::is_valid_policy_bits(bits));
  EXPECT_EQ(bits >> 60, 0xCULL);
  EXPECT_EQ((bits >> 59) & 1ULL, 0ULL);
  EXPECT_EQ((bits >> 56) & 7ULL, 2ULL);
  EXPECT_EQ((bits >> 53) & 7ULL, 3ULL);
  EXPECT_EQ(bits_to_float(static_cast<uint32_t>(bits)), 0.5f);

  uint64_t absent_secondary = 0;
  ASSERT_TRUE(flash_gpgpu_sim::encode_fractional_policy(0, 7, 1.0f,
                                                        &absent_secondary));
  EXPECT_NE(absent_secondary, bits);
  EXPECT_TRUE(flash_gpgpu_sim::is_valid_policy_bits(absent_secondary));
}

TEST(CreatePolicyBitsTest, FractionalRejectsBadInputs) {
  uint64_t bits = 0xdeadbeefULL;
  EXPECT_FALSE(flash_gpgpu_sim::encode_fractional_policy(5, 7, 0.5f, &bits));
  EXPECT_FALSE(flash_gpgpu_sim::encode_fractional_policy(7, 7, 0.5f, &bits));
  EXPECT_FALSE(flash_gpgpu_sim::encode_fractional_policy(2, 5, 0.5f, &bits));
  EXPECT_FALSE(
      flash_gpgpu_sim::encode_fractional_policy(2, 7, -0.25f, &bits));
  EXPECT_FALSE(
      flash_gpgpu_sim::encode_fractional_policy(2, 7, 1.25f, &bits));
  EXPECT_FALSE(flash_gpgpu_sim::encode_fractional_policy(
      2, 7, std::numeric_limits<float>::quiet_NaN(), &bits));
  EXPECT_FALSE(flash_gpgpu_sim::encode_fractional_policy(
      2, 7, std::numeric_limits<float>::infinity(), &bits));
  EXPECT_FALSE(
      flash_gpgpu_sim::encode_fractional_policy(2, 7, 0.5f, nullptr));
  EXPECT_EQ(bits, 0xdeadbeefULL);
  EXPECT_FALSE(flash_gpgpu_sim::is_valid_policy_bits(0));
  EXPECT_FALSE(flash_gpgpu_sim::is_valid_policy_bits(bits));
}

TEST(CreatePolicyBitsTest, RangeEncodingDistinguishesInputs) {
  uint64_t a = 0, b = 0, c = 0, d = 0;
  ASSERT_TRUE(flash_gpgpu_sim::encode_range_policy(2, 1, 0x100000, 0x100000,
                                                   0x200000, &a));
  ASSERT_TRUE(flash_gpgpu_sim::encode_range_policy(2, 1, 0x100000, 0x100000,
                                                   0x200000, &b));
  ASSERT_TRUE(flash_gpgpu_sim::encode_range_policy(2, 1, 0x200000, 0x100000,
                                                   0x200000, &c));
  ASSERT_TRUE(flash_gpgpu_sim::encode_range_policy(2, 1, 0x100000, 0x80000,
                                                   0x200000, &d));
  EXPECT_EQ(a, b);
  EXPECT_NE(a, c);
  EXPECT_NE(a, d);
  EXPECT_TRUE(flash_gpgpu_sim::is_valid_policy_bits(a));
  EXPECT_EQ((a >> 59) & 1ULL, 1ULL);
  EXPECT_EQ((a >> 56) & 7ULL, 2ULL);
  EXPECT_EQ((a >> 53) & 7ULL, 1ULL);
}

TEST(CreatePolicyBitsTest, RangeRejectsBadInputs) {
  uint64_t bits = 7;
  EXPECT_FALSE(
      flash_gpgpu_sim::encode_range_policy(2, 7, 0x1000, 0, 0, &bits));
  EXPECT_FALSE(
      flash_gpgpu_sim::encode_range_policy(2, 7, 0x1000, 0x2000, 0x1000,
                                           &bits));
  EXPECT_FALSE(
      flash_gpgpu_sim::encode_range_policy(9, 7, 0x1000, 0, 0x1000, &bits));
  EXPECT_EQ(bits, 7ULL);
  // primary-size == 0 and primary-size == total-size are both legal.
  EXPECT_TRUE(
      flash_gpgpu_sim::encode_range_policy(2, 7, 0x1000, 0, 0x1000, &bits));
  EXPECT_TRUE(flash_gpgpu_sim::encode_range_policy(2, 7, 0x1000, 0x1000,
                                                   0x1000, &bits));
}

TEST(AtomF32NoFtzTest, SubnormalsPreserved) {
  const float tiny = bits_to_float(1);  // smallest subnormal
  EXPECT_GT(tiny, 0.0f);
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_add_noftz(tiny, tiny),
            bits_to_float(2));
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_min_noftz(tiny, 1.0f), tiny);
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_max_noftz(tiny, 0.0f), tiny);
}

TEST(AtomF32NoFtzTest, MinMaxNanAndSignedZero) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_min_noftz(nan, 3.0f), 3.0f);
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_min_noftz(3.0f, nan), 3.0f);
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_max_noftz(nan, -3.0f), -3.0f);
  EXPECT_TRUE(std::isnan(flash_gpgpu_sim::atom_f32_add_noftz(nan, 1.0f)));
  EXPECT_TRUE(
      std::signbit(flash_gpgpu_sim::atom_f32_min_noftz(-0.0f, 0.0f)));
  EXPECT_TRUE(
      std::signbit(flash_gpgpu_sim::atom_f32_min_noftz(0.0f, -0.0f)));
  EXPECT_FALSE(
      std::signbit(flash_gpgpu_sim::atom_f32_max_noftz(-0.0f, 0.0f)));
  EXPECT_TRUE(
      std::signbit(flash_gpgpu_sim::atom_f32_max_noftz(-0.0f, -0.0f)));
  EXPECT_EQ(flash_gpgpu_sim::atom_f32_add_noftz(1.5f, -0.5f), 1.0f);
}

}  // namespace
