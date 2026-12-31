#include <gtest/gtest.h>
#include "parser_context.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include <tuple>
#include <unistd.h>

TEST(PtxSharedAlignment, ExplicitAlignmentSurvivesPrefixAndSmallObject) {
  auto *ctx = host_parser_test::context();
  const char *text = R"(.version 8.6
.target sm_100
.address_size 64
.entry shared_alignment_probe() {
  .shared .align 8 .b8 prefix[8];
  .shared .align 1024 .b8 small[4];
  .shared .align 1024 .b8 tile[4096];
  .shared .align 16 .b8 tail[16];
  ret;
})";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(text, 99186);
  ASSERT_NE(symbols, nullptr);
  auto *entry = symbols->lookup_function("shared_alignment_probe");
  ASSERT_NE(entry, nullptr);
  auto *scope = entry->get_symtab();
  const auto small = scope->lookup("small")->get_address();
  const auto tile = scope->lookup("tile")->get_address();
  const auto tail = scope->lookup("tail")->get_address();
  EXPECT_EQ(small % 1024, 0u);
  EXPECT_EQ(tile % 1024, 0u);
  EXPECT_GE(small, 8u);
  EXPECT_GE(tile, small + 4);
  EXPECT_GE(tail, tile + 4096);
  EXPECT_EQ(tail % 16, 0u);
}

TEST(PtxSharedAlignment, NonPowerOfTwoArraySizeDoesNotOverrideDeclaration) {
  auto *ctx = host_parser_test::context();
  const char *text = R"(.version 8.6
.target sm_100
.address_size 64
.entry shared_uneven_probe() {
  .shared .align 8 .b8 prefix[8];
  .shared .align 8 .b8 uneven[12];
  .shared .align 16 .b8 next[24];
  ret;
})";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(text, 99187);
  ASSERT_NE(symbols, nullptr);
  auto *entry = symbols->lookup_function("shared_uneven_probe");
  ASSERT_NE(entry, nullptr);
  auto *scope = entry->get_symtab();
  const auto uneven = scope->lookup("uneven")->get_address();
  const auto next = scope->lookup("next")->get_address();
  EXPECT_EQ(uneven % 8, 0u);
  EXPECT_EQ(next % 16, 0u);
  EXPECT_GE(uneven, 8u);
  EXPECT_GE(next, uneven + 12);
}

namespace {
function_info *parse_shared_layout(const std::string &declarations,
                                  const std::string &body = "ret;") {
  static unsigned id = 99200;
  const std::string name = "shared_layout_" + std::to_string(id);
  const std::string text = ".version 8.6\n.target sm_100\n.address_size 64\n" +
                           declarations + "\n.entry " + name + "() {\n" +
                           body + "\n}";
  auto *ctx = host_parser_test::context();
  const bool guided = ctx->ptx_reorder_sass_guided;
  ctx->ptx_reorder_sass_guided = false;  // Exercise our parser, including invalid PTX.
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(text.c_str(), id++);
  ctx->ptx_reorder_sass_guided = guided;
  return symbols->lookup_function(name.c_str());
}

class SharedVectorLayout : public ::testing::TestWithParam<std::tuple<int, int>> {};

TEST_P(SharedVectorLayout, NeighbourWritesPreserveAllVectorElements) {
  const unsigned lanes = std::get<0>(GetParam());
  const unsigned count = std::get<1>(GetParam());
  const unsigned elements = lanes * count;
  const std::string suffix = count == 1 ? "" : "[" + std::to_string(count) + "]";
  auto *entry = parse_shared_layout("",
      ".shared .align 8 .b8 prefix[8];\n"
      ".shared .align 16 .b8 small[8];\n"
      ".shared .v" + std::to_string(lanes) + " .u32 vec" + suffix + ";\n"
      ".shared .align 16 .b8 tail[16];\nret;");
  ASSERT_NE(entry, nullptr);
  auto *scope = entry->get_symtab();
  auto *vec = scope->lookup("vec");
  const auto address = vec->get_address();
  const auto tail = scope->lookup("tail")->get_address();
  EXPECT_EQ(vec->get_size_in_bytes(), elements * sizeof(uint32_t));
  EXPECT_EQ(address % (lanes * sizeof(uint32_t)), 0u);
  EXPECT_GE(tail, address + elements * sizeof(uint32_t));
  // Place both objects in one memory image at the parser's addresses.
  // Independent host objects would hide an allocation overlap.
  std::vector<uint32_t> memory((tail + elements * sizeof(uint32_t) + 16) / 4);
  std::vector<uint32_t> expected(elements);
  for (unsigned i = 0; i < elements; ++i) expected[i] = 11 * (i + 1);
  const uint32_t marker = 55;
  std::copy(expected.begin(), expected.end(), memory.begin() + address / 4);
  memory[tail / 4] = marker;
  std::vector<uint32_t> actual(elements);
  std::copy_n(memory.begin() + address / 4, elements, actual.begin());
  EXPECT_EQ(actual, expected);
  const uint32_t tail_value = memory[tail / 4];
  EXPECT_EQ(tail_value, marker);
}
INSTANTIATE_TEST_SUITE_P(Vectors, SharedVectorLayout, ::testing::Combine(::testing::Values(2, 4), ::testing::Values(1, 3)));

TEST(PtxSharedAlignment, DeclarationVectorDoesNotModifyNextInstruction) {
  auto *entry = parse_shared_layout("", ".reg .u32 r;\n"
      ".shared .v4 .u32 vec;\nmov.u32 r, 1;\nret;");
  ASSERT_NE(entry, nullptr);
  const auto *inst = entry->get_dyn_inst(entry->get_start_PC());
  ASSERT_NE(inst, nullptr);
  EXPECT_EQ(inst->get_vector(), 0u);
}

TEST(PtxSharedAlignment, UnsizedExternDoesNotConsumeStaticSpace) {
  auto *entry = parse_shared_layout(
      ".shared .align 8 .b8 prefix[8];\n"
      ".extern .shared .align 1024 .b8 dyn[];",
      ".reg .u64 address;\n.shared .u32 small;\n.shared .u32 tail;\n"
      "mov.u64 address, dyn;\nret;");
  ASSERT_NE(entry, nullptr);
  auto *scope = entry->get_symtab();
  EXPECT_EQ(scope->lookup("small")->get_address(), 8u);
  EXPECT_EQ(scope->lookup("tail")->get_address(), 12u);
  EXPECT_EQ(scope->get_shared_next(), 16u);
  entry->recognize_dynamic_shared_mem();
  for (int bytes : {16, 0, 33, 16}) {
    entry->alloc_dyn_shared_mem(bytes);
    EXPECT_EQ(scope->lookup("dyn")->get_address(), 1024u);
    EXPECT_EQ(scope->get_shared_next(), 16u);
  }
}

TEST(PtxSharedAlignment, RejectsExplicitInvalidAlignment) {
  for (const char *alignment : {"0", "-1", "3"}) {
    EXPECT_DEATH({
      dup2(STDERR_FILENO, STDOUT_FILENO);
      parse_shared_layout(
        ".shared .align " + std::string(alignment) + " .b8 invalid[4];");
    },
        "alignment must be a positive power of two");
  }
}
}  // namespace
