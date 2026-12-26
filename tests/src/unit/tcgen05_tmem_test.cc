#include <gtest/gtest.h>

#include "gpgpu-sim/flash/tcgen05.h"
#include "gpgpu-sim/flash/sass/decode/tmem_instruction.h"

#include <cstring>

using namespace flash_gpgpu_sim;

namespace {

constexpr tcgen05_tmem_scope_t kScope0{0, 0, 1};
constexpr tcgen05_tmem_scope_t kScope1{0, 1, 1};
constexpr tcgen05_tmem_scope_t kScopeGroup2{0, 0, 2};

std::vector<uint32_t> sequence(uint32_t first, uint32_t count) {
  std::vector<uint32_t> values;
  values.reserve(count);
  for (uint32_t i = 0; i < count; ++i) values.push_back(first + i);
  return values;
}

uint64_t make_shared_desc(uint32_t start, uint32_t lbo, uint32_t sbo,
                          uint8_t swizzle = 0) {
  return ((static_cast<uint64_t>((start >> 4) & 0x3fff)) << 0) |
         ((static_cast<uint64_t>((lbo >> 4) & 0x3fff)) << 16) |
         ((static_cast<uint64_t>((sbo >> 4) & 0x3fff)) << 32) |
         (static_cast<uint64_t>(1) << 46) |
         (static_cast<uint64_t>(swizzle) << 61);
}

uint32_t make_f16_idesc(uint32_t m, uint32_t n, bool transpose_b = false) {
  return (TCGEN05_MMA_TYPE_FIELD_ONE << 4) | ((n >> 3) << 17) |
         (static_cast<uint32_t>(transpose_b) << 16) | ((m >> 4) << 24);
}

}  // namespace

TEST(Tcgen05TmemTest, AllocSingleCTA) {
  tcgen05_tmem_manager_t manager;

  uint32_t base = manager.alloc(kScope0, 64);

  EXPECT_TRUE(manager.has_allocation(kScope0, base));
  EXPECT_EQ(manager.allocation_count(kScope0), 1u);
  EXPECT_TRUE(manager.contains_range(kScope0, base, 64));
  EXPECT_FALSE(manager.contains_range(kScope0, base + 63, 2));
}

TEST(Tcgen05TmemTest, AllocNoOverlap) {
  tcgen05_tmem_manager_t manager;

  uint32_t first = manager.alloc(kScope0, 64);
  uint32_t second = manager.alloc(kScope0, 32);

  EXPECT_GE(second, first + 64);
  EXPECT_TRUE(manager.contains_range(kScope0, first, 64));
  EXPECT_TRUE(manager.contains_range(kScope0, second, 32));
  EXPECT_FALSE(manager.contains_range(kScope0, first + 60, 8));
}

TEST(Tcgen05TmemTest, DeallocReleasesRange) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);

  manager.write_words(kScope0, base, sequence(0x10, 8));
  manager.dealloc(kScope0, base, 32);

  EXPECT_FALSE(manager.has_allocation(kScope0, base));
  EXPECT_FALSE(manager.contains_range(kScope0, base, 1));
  EXPECT_EQ(manager.allocation_count(kScope0), 0u);
}

TEST(Tcgen05TmemTest, DeallocationRejectsStaleAccessAndReusesColumns) {
  tcgen05_tmem_manager_t manager;
  for (unsigned round = 0; round < 40; ++round) {
    const auto base = manager.alloc(kScope0, 64);
    EXPECT_EQ(base, 0u);
    EXPECT_EQ(manager.read_words(kScope0, base, 1)[0], 0u);
    manager.write_words(kScope0, base, {round + 1});
    manager.dealloc(kScope0, base, 64);
    EXPECT_DEATH(manager.read_words(kScope0, base, 1), "outside allocation");
  }
}

TEST(Tcgen05TmemTest, RelinquishPermitIsIdempotentForNow) {
  tcgen05_tmem_manager_t manager;

  EXPECT_FALSE(manager.permit_relinquished(kScope0));
  manager.relinquish_alloc_permit(kScope0);
  manager.relinquish_alloc_permit(kScope0);

  EXPECT_TRUE(manager.permit_relinquished(kScope0));
}

TEST(Tcgen05TmemTest, AllocRejectsColumnsBelowMinimum) {
  tcgen05_tmem_manager_t manager;

  EXPECT_DEATH(manager.alloc(kScope0, 16), "ncols must be in");
}

TEST(Tcgen05TmemTest, AllocRejectsColumnsAboveMaximum) {
  tcgen05_tmem_manager_t manager;

  EXPECT_DEATH(manager.alloc(kScope0, 1024), "ncols must be in");
}

TEST(Tcgen05TmemTest, AllocRejectsNonPowerOfTwoColumns) {
  tcgen05_tmem_manager_t manager;

  EXPECT_DEATH(manager.alloc(kScope0, 48), "power of two");
}

TEST(Tcgen05TmemTest, AllocRejectsIncreasingSizeWithinCta) {
  tcgen05_tmem_manager_t manager;

  uint32_t base = manager.alloc(kScope0, 64);
  EXPECT_TRUE(manager.has_allocation(kScope0, base));
  EXPECT_DEATH(manager.alloc(kScope0, 128), "must not increase");
}

TEST(Tcgen05TmemTest, AllocAllowsEqualAndDecreasingSizesWithinCta) {
  tcgen05_tmem_manager_t manager;

  uint32_t first = manager.alloc(kScope0, 64);
  uint32_t second = manager.alloc(kScope0, 64);
  uint32_t third = manager.alloc(kScope0, 32);

  EXPECT_TRUE(manager.contains_range(kScope0, first, 64));
  EXPECT_TRUE(manager.contains_range(kScope0, second, 64));
  EXPECT_TRUE(manager.contains_range(kScope0, third, 32));
}

TEST(Tcgen05TmemTest, AllocRejectsAfterRelinquishPermit) {
  tcgen05_tmem_manager_t manager;

  manager.relinquish_alloc_permit(kScope0);

  EXPECT_DEATH(manager.alloc(kScope0, 32), "relinquish_alloc_permit");
}

TEST(Tcgen05TmemTest, DeallocRequiresMatchingRange) {
  tcgen05_tmem_manager_t manager;

  uint32_t base = manager.alloc(kScope0, 64);

  EXPECT_DEATH(manager.dealloc(kScope0, base, 32), "size does not match");
}

TEST(Tcgen05TmemTest, AddressDecodeRegisterAndSymbolicBase) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);
  uint32_t register_offset = 4;
  uint32_t symbolic_address = base + register_offset;

  manager.write_words(kScope0, symbolic_address, {0xdeadbeef});

  EXPECT_EQ(manager.read_words(kScope0, symbolic_address, 1)[0], 0xdeadbeefu);
}

TEST(Tcgen05TmemTest, BoundsRejectOverflow) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);

  EXPECT_TRUE(manager.contains_range(kScope0, base + 31, 1));
  EXPECT_FALSE(manager.contains_range(kScope0, base + 31, 2));
  EXPECT_FALSE(manager.contains_range(kScope0, base + 32, 1));
}

TEST(Tcgen05TmemTest, EncodedLaneBitsDoNotAffectColumnBounds) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 64);
  uint32_t lane32_base = tcgen05_encode_tmem_address(32, base);
  std::vector<uint32_t> values = sequence(0x6000, 16);

  EXPECT_TRUE(manager.contains_range(kScope0, lane32_base, 16));

  manager.write_words(kScope0, lane32_base, values);

  EXPECT_EQ(manager.read_words(kScope0, lane32_base, 16), values);
  EXPECT_EQ(manager.read_words(kScope0, base, 16), std::vector<uint32_t>(16, 0));
}

TEST(Tcgen05TmemTest, MatrixStoreUsesRowsAsTmemLanes) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);
  std::vector<uint32_t> values = {1, 2, 3, 4, 5, 6};

  manager.write_matrix_words(kScope0, base, values, /*rows=*/2, /*columns=*/3);

  EXPECT_EQ(manager.read_words(kScope0, tcgen05_encode_tmem_address(0, base),
                               3),
            std::vector<uint32_t>({1, 2, 3}));
  EXPECT_EQ(manager.read_words(kScope0, tcgen05_encode_tmem_address(1, base),
                               3),
            std::vector<uint32_t>({4, 5, 6}));
}

TEST(Tcgen05TmemTest, PackedU16MatrixReadSplitsWordsByRow) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);
  std::vector<uint32_t> values = {0x00020001u, 0x00040003u, 0x00060005u,
                                  0x00080007u};

  manager.write_matrix_words(kScope0, base, values, /*rows=*/2,
                             /*columns=*/2);

  EXPECT_EQ(manager.read_matrix_packed_u16(kScope0, base, /*rows=*/2,
                                           /*columns=*/4),
            std::vector<uint16_t>({1, 2, 3, 4, 5, 6, 7, 8}));
}

TEST(Tcgen05TmemTest, StoreLoadRoundTripX16) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);
  std::vector<uint32_t> values = sequence(100, 16);

  manager.write_words(kScope0, base, values);

  EXPECT_EQ(manager.read_words(kScope0, base, 16), values);
}

TEST(Tcgen05TmemTest, StoreLoadRoundTripX32) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);
  std::vector<uint32_t> values = sequence(200, 32);

  manager.write_words(kScope0, base, values);

  EXPECT_EQ(manager.read_words(kScope0, base, 32), values);
}

TEST(Tcgen05TmemTest, UnwrittenWordsReadAsZero) {
  tcgen05_tmem_manager_t manager;
  uint32_t base = manager.alloc(kScope0, 32);

  EXPECT_EQ(manager.read_words(kScope0, base, 4),
            std::vector<uint32_t>({0, 0, 0, 0}));
}

TEST(Tcgen05TmemTest, ScopeIsolation) {
  tcgen05_tmem_manager_t manager;
  uint32_t scope0_base = manager.alloc(kScope0, 32);
  uint32_t scope1_base = manager.alloc(kScope1, 32);
  uint32_t group2_base = manager.alloc(kScopeGroup2, 32);

  manager.write_words(kScope0, scope0_base, {1, 2, 3, 4});
  manager.write_words(kScope1, scope1_base, {5, 6, 7, 8});
  manager.write_words(kScopeGroup2, group2_base, {9, 10, 11, 12});

  EXPECT_EQ(manager.read_words(kScope0, scope0_base, 4),
            std::vector<uint32_t>({1, 2, 3, 4}));
  EXPECT_EQ(manager.read_words(kScope1, scope1_base, 4),
            std::vector<uint32_t>({5, 6, 7, 8}));
  EXPECT_EQ(manager.read_words(kScopeGroup2, group2_base, 4),
            std::vector<uint32_t>({9, 10, 11, 12}));
}

TEST(Tcgen05TmemTest, ClearCtaRemovesAllCtaGroups) {
  tcgen05_tmem_manager_t manager;
  uint32_t scope0_base = manager.alloc(kScope0, 32);
  uint32_t group2_base = manager.alloc(kScopeGroup2, 32);
  uint32_t scope1_base = manager.alloc(kScope1, 32);

  manager.clear_cta(/*sm_id=*/0, /*cta_id=*/0);

  EXPECT_FALSE(manager.has_allocation(kScope0, scope0_base));
  EXPECT_FALSE(manager.has_allocation(kScopeGroup2, group2_base));
  EXPECT_TRUE(manager.has_allocation(kScope1, scope1_base));
}

TEST(Tcgen05TmemTest, ClearCtaRemovesPermitState) {
  tcgen05_tmem_manager_t manager;

  manager.relinquish_alloc_permit(kScope0);
  manager.clear_cta(/*sm_id=*/0, /*cta_id=*/0);

  uint32_t base = manager.alloc(kScope0, 32);

  EXPECT_TRUE(manager.has_allocation(kScope0, base));
  EXPECT_FALSE(manager.permit_relinquished(kScope0));
}

TEST(Tcgen05TmemTest, DecodeSharedMemoryDescriptorF16) {
  uint64_t encoded = make_shared_desc(/*start=*/0x120, /*lbo=*/0x40,
                                      /*sbo=*/0x80, /*swizzle=*/2);

  tcgen05_shared_descriptor_t desc =
      tcgen05_decode_shared_descriptor(encoded);

  EXPECT_EQ(desc.start_address, 0x120u);
  EXPECT_EQ(desc.leading_dimension_byte_offset, 0x40u);
  EXPECT_EQ(desc.stride_dimension_byte_offset, 0x80u);
  EXPECT_EQ(desc.fixed_constant, 1u);
  EXPECT_FALSE(desc.leading_dimension_absolute);
  EXPECT_EQ(desc.swizzle_mode, 2u);
}

TEST(Tcgen05TmemTest, DecodeInstructionDescriptorF16) {
  tcgen05_mma_descriptor_t desc =
      tcgen05_decode_f16_mma_descriptor(make_f16_idesc(64, 8), 1);

  EXPECT_FALSE(desc.sparse);
  EXPECT_EQ(desc.d_type, TCGEN05_MMA_TYPE_FIELD_ONE);
  EXPECT_EQ(desc.a_type, TCGEN05_MMA_TYPE_FIELD_F16);
  EXPECT_EQ(desc.b_type, TCGEN05_MMA_TYPE_FIELD_F16);
  EXPECT_FALSE(desc.transpose_a);
  EXPECT_FALSE(desc.transpose_b);
  EXPECT_EQ(desc.m, 64u);
  EXPECT_EQ(desc.n, 8u);
  EXPECT_EQ(desc.k, 16u);
}

TEST(Tcgen05TmemTest, MmaF16KnownPatternNoAccum) {
  tcgen05_mma_descriptor_t desc =
      tcgen05_decode_f16_mma_descriptor(make_f16_idesc(64, 8), 1);
  std::vector<uint16_t> a(desc.m * desc.k, tcgen05_f32_to_f16(1.0f));
  std::vector<uint16_t> b(desc.k * desc.n);
  for (uint32_t k = 0; k < desc.k; ++k) {
    for (uint32_t n = 0; n < desc.n; ++n) {
      // A non-transposed B descriptor is N rows of K elements.
      b[n * desc.k + k] = tcgen05_f32_to_f16(static_cast<float>(n + 1));
    }
  }

  std::vector<uint32_t> result =
      tcgen05_mma_f16_compute_words(desc, a, b, {}, false);

  ASSERT_EQ(result.size(), desc.m * desc.n);
  EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(result[0]), 16.0f);
  EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(result[7]), 128.0f);
  EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(result[(desc.m - 1) * desc.n + 3]),
                  64.0f);
}

TEST(Tcgen05TmemTest, MmaF16KnownPatternWithAccum) {
  tcgen05_mma_descriptor_t desc =
      tcgen05_decode_f16_mma_descriptor(make_f16_idesc(64, 8), 1);
  std::vector<uint16_t> a(desc.m * desc.k, tcgen05_f32_to_f16(1.0f));
  std::vector<uint16_t> b(desc.k * desc.n, tcgen05_f32_to_f16(1.0f));
  std::vector<uint32_t> input_d(desc.m * desc.n,
                                tcgen05_f32_to_bits(2.5f));

  std::vector<uint32_t> result =
      tcgen05_mma_f16_compute_words(desc, a, b, input_d, true);

  ASSERT_EQ(result.size(), desc.m * desc.n);
  EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(result[0]), 18.5f);
  EXPECT_FLOAT_EQ(tcgen05_bits_to_f32(result.back()), 18.5f);
}

TEST(Tcgen05TmemTest, GroupMetadataAliasesOnePhysicalCtaStorage) {
  tcgen05_tmem_manager_t manager;
  const unsigned base = manager.alloc(kScopeGroup2, 64);
  manager.write_words(kScopeGroup2, base, {7, 11, 13, 17});
  EXPECT_EQ(manager.read_words(kScope0, base, 4),
            std::vector<uint32_t>({7, 11, 13, 17}));
  manager.write_words(kScope0, base + 2, {19});
  EXPECT_EQ(manager.read_words(kScopeGroup2, base + 2, 1),
            std::vector<uint32_t>({19}));
  const unsigned peer = manager.alloc(kScope1, 64);
  manager.write_words(kScope1, peer, {23});
  EXPECT_EQ(manager.read_words(kScopeGroup2, base, 1),
            std::vector<uint32_t>({7}));
  manager.relinquish_alloc_permit(kScopeGroup2);
  EXPECT_TRUE(manager.permit_relinquished(kScope0));
  EXPECT_FALSE(manager.permit_relinquished(kScope1));
  manager.dealloc(kScope0, base, 64);
  EXPECT_FALSE(manager.has_allocation(kScopeGroup2, base));
}

TEST(Tcgen05TmemTest, OutputMasksSelectPhysicalLanesAcrossAccumulatorLayouts) {
  for (unsigned layout = 0; layout < 4; ++layout) {
    tcgen05_tmem_manager_t tm;
    const auto allocation = tm.alloc(kScope0, 32);
    tm.write_matrix_words(kScope0, allocation,
                          std::vector<uint32_t>(128 * 32, 7), 128, 32);
    const bool folded = layout == 3;
    const unsigned rows = layout == 0 ? 128 : 64;
    const unsigned base = allocation + (layout == 2 ? (16u << 16) : 0);
    const uint32_t mask[] = {0x80000001, 0x00010002, 0xffffffff, 0};
    auto logical = sequence(100, rows * 16);
    tm.write_accumulator(kScope0, base, logical, rows, 16, folded, mask);
    // Check the complete physical image, including unused rows/columns.
    auto actual = tm.read_matrix_words(kScope0, allocation, 128, 32);
    for (unsigned lane = 0; lane < 128; ++lane)
      for (unsigned col = 0; col < 32; ++col) {
        uint32_t expected = 7;
        const bool selected = layout == 0 || folded ||
                              (layout == 1 ? lane % 32 < 16 : lane % 32 >= 16);
        if (selected && col < (folded ? 8u : 16u) &&
            !(mask[lane / 32] & (1u << (lane % 32)))) {
          const unsigned row = folded        ? lane % 64
                               : rows == 128 ? lane
                                             : (lane / 32) * 16 + lane % 16;
          expected = 100 + row * 16 + col + (folded ? lane / 64 * 8 : 0);
        }
        EXPECT_EQ(actual[lane * 32 + col], expected)
            << layout << ':' << lane << ':' << col;
      }
  }
}

TEST(Tcgen05TmemTest, ShiftValidatesBeforeChangingStorage) {
  tcgen05_tmem_manager_t manager;
  const auto base = manager.alloc(kScope0, 32);
  const auto image = sequence(17, 128 * 32);
  manager.write_matrix_words(kScope0, base, image, 128, 32);
  for (uint32_t address : {base + (1u << 16), base + (128u << 16), base + 25}) {
    EXPECT_FALSE(manager.shift_down(kScope0, address));
    EXPECT_EQ(manager.read_matrix_words(kScope0, base, 128, 32), image);
  }
  EXPECT_FALSE(manager.shift_down(kScope1, base));
  ASSERT_TRUE(manager.shift_down(kScope0, base + (32u << 16) + 8));
  const auto actual = manager.read_matrix_words(kScope0, base, 128, 32);
  for (unsigned row = 0; row < 128; ++row)
    for (unsigned col = 0; col < 32; ++col) {
      const unsigned src = row % 32 < 31 && col >= 8 && col < 16
                               ? row + 1 : row;
      EXPECT_EQ(actual[row * 32 + col], image[src * 32 + col]);
    }
}

TEST(Tcgen05TmemTest, PhysicalCapacityIsSharedByCtasAndIndependentAcrossSms) {
  tcgen05_tmem_manager_t manager;
  const tcgen05_tmem_scope_t peer_sm{1, 0};
  auto a = manager.alloc(kScope0, 256);
  auto b = manager.alloc(kScope1, 256);
  EXPECT_NE(a, b);
  EXPECT_FALSE(manager.can_alloc({0, 2}, 32));
  EXPECT_TRUE(manager.can_alloc(peer_sm, 512));
  manager.dealloc(kScope0, a, 256);
  EXPECT_TRUE(manager.can_alloc({0, 2}, 256));
  EXPECT_EQ(manager.alloc({0, 2}, 256), a);
}

TEST(Tcgen05TmemTest, PairChoosesCommonFreeColumnsAfterUnequalHistory) {
  tcgen05_tmem_manager_t manager;
  const tcgen05_tmem_scope_t peer{1, 0, 2};
  const auto prefix = manager.alloc(kScope1, 64);
  const auto a = manager.alloc(kScopeGroup2, 32, &peer);
  const auto b = manager.alloc(peer, 32, &kScopeGroup2);
  EXPECT_EQ(a, b);
  EXPECT_EQ(a, prefix + 64);
  EXPECT_EQ(manager.allocation_count(kScope0), 1u);
  EXPECT_EQ(manager.allocation_count(peer), 1u);
  manager.dealloc(kScope0, a, 32);
  manager.dealloc(peer, b, 32);
}

TEST(Tcgen05TmemTest, NativePairFailureDoesNotPartiallyReserve) {
  tcgen05_tmem_manager_t manager;
  const tcgen05_tmem_scope_t peer{1, 0};
  manager.alloc({1, 1}, 512);
  uint32_t base;
  EXPECT_FALSE(manager.try_alloc_native(kScope0, 32, base, &peer));
  EXPECT_EQ(manager.allocation_count(kScope0), 0u);
  EXPECT_TRUE(manager.can_alloc(kScope1, 512));
  manager.clear_cta(1, 1);
  ASSERT_TRUE(manager.try_alloc_native(kScope0, 32, base, &peer));
  EXPECT_EQ(base, 0u);
  manager.free_native(kScope0, ~1u);
  manager.free_native(peer, ~1u);
  EXPECT_TRUE(manager.can_alloc(kScope0, 512));
  EXPECT_TRUE(manager.can_alloc(peer, 512));
}

TEST(Tcgen05TmemTest, RetiringOneCtaDoesNotReleaseAnotherCtasCapacity) {
  tcgen05_tmem_manager_t manager;
  manager.alloc(kScope0, 256);
  const auto base = manager.alloc(kScope1, 256);
  manager.clear_cta(0, 0);
  EXPECT_TRUE(manager.has_allocation(kScope1, base));
  EXPECT_FALSE(manager.can_alloc({0, 2}, 512));
  EXPECT_EQ(manager.alloc({0, 2}, 256), 0u);
  manager.reset();
  EXPECT_TRUE(manager.can_alloc(kScope0, 512));
}

TEST(Tcgen05TmemTest, PtxPairRendezvousReservesOnceAndWaitsForBothFrees) {
  tcgen05_tmem_manager_t manager;
  const tcgen05_tmem_scope_t peer{1, 0, 2};
  EXPECT_FALSE(manager.prepare_alloc(kScopeGroup2, 256, &peer));
  EXPECT_EQ(manager.allocation_count(kScopeGroup2), 0u);
  ASSERT_TRUE(manager.prepare_alloc(peer, 256, &kScopeGroup2));
  ASSERT_TRUE(manager.prepare_alloc(kScopeGroup2, 256, &peer));
  auto a = manager.alloc(kScopeGroup2, 256, &peer);
  auto b = manager.alloc(peer, 256, &kScopeGroup2);
  EXPECT_EQ(a, b);
  EXPECT_FALSE(manager.prepare_dealloc(kScopeGroup2, a, 256, peer));
  EXPECT_TRUE(manager.has_allocation(kScopeGroup2, a));
  ASSERT_TRUE(manager.prepare_dealloc(peer, b, 256, kScopeGroup2));
  manager.dealloc(peer, b, 256);
  ASSERT_TRUE(manager.prepare_dealloc(kScopeGroup2, a, 256, peer));
  manager.dealloc(kScopeGroup2, a, 256);
  EXPECT_FALSE(manager.prepare_alloc(peer, 256, &kScopeGroup2));
  EXPECT_TRUE(manager.prepare_alloc(kScopeGroup2, 256, &peer));
}

TEST(Tcgen05TmemTest, AdmissionReservationCannotBeStolenBeforeInstructionIssue) {
  tcgen05_tmem_manager_t manager;
  ASSERT_TRUE(manager.prepare_alloc(kScope0, 512, nullptr));
  EXPECT_FALSE(manager.prepare_alloc(kScope1, 32, nullptr));
  ASSERT_TRUE(manager.prepare_alloc(kScope0, 512, nullptr));
  EXPECT_EQ(manager.alloc(kScope0, 512), 0u);
  manager.dealloc(kScope0, 0, 512);
  ASSERT_TRUE(manager.prepare_alloc(kScope1, 32, nullptr));
  EXPECT_EQ(manager.alloc(kScope1, 32), 0u);
}

TEST(Tcgen05TmemTest, NativeTransferDecodeCoversShapesAndRejectsOversizedVectors) {
  using flash_gpgpu_sim::sass::decode_tmem_transfer;
  for (const char *prefix : {"LDTM", "STTM"})
    for (unsigned bits : {64u, 128u, 256u})
      for (unsigned count = 1; count <= 128; count *= 2)
        for (bool packed : {false, true}) {
          const std::string op = std::string(prefix) + ".16dp" +
              std::to_string(bits) + "bit" + (count == 1 ? "" : ".x" + std::to_string(count)) +
              (packed ? (prefix[0] == 'S' ? ".EXPAND16BIT" : ".PACK16BIT") : "");
          const auto layout = decode_tmem_transfer(op);
          EXPECT_EQ(layout.words, count * bits / 64 <= 128 ? count * bits / 64 : 0) << op;
          EXPECT_EQ(layout.bits, bits);
          EXPECT_EQ(layout.lanes, 16u);
          EXPECT_EQ(layout.packed, packed);
        }
  EXPECT_EQ(decode_tmem_transfer("LDTM.x128.PACK16BIT").words, 128u);
  EXPECT_EQ(decode_tmem_transfer("STTM.16dp32bit_t16_t31.x128.EXPAND16BIT").half, 1);
  for (const char *invalid : {"LDTM.x0", "LDTM.x3", "LDTM.x256", "STTM.PACK16BIT",
                              "LDTM.EXPAND16BIT", "LDTM.16dp32bit", "LDTM.x2.junk"})
    EXPECT_EQ(decode_tmem_transfer(invalid).words, 0u) << invalid;
}
