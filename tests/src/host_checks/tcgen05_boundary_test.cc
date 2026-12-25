#include <gtest/gtest.h>
#include <cstdlib>
#include <string>

#include "parser_context.h"
#include "gpgpu-sim/flash/tcgen05.h"
#include "gpgpu-sim/flash/tb_cluster.h"
#include "kernel_info.h"

namespace {
function_info *parse(const std::string &body, bool narrow = false) {
  auto *ctx = host_parser_test::context();
  const bool reorder = ctx->ptx_reorder_enabled;
  const bool guided = ctx->ptx_reorder_sass_guided;
  ctx->ptx_reorder_enabled = ctx->ptx_reorder_sass_guided = false;
  const std::string text = ".version 8.6\n.target sm_100\n.address_size 64\n"
      ".entry boundary_probe() { .reg ." + std::string(narrow ? "b32" : "b64") +
      " addr; " + body + " ret; }\n";
  auto *symbols = ctx->gpgpu_ptx_sim_load_ptx_from_string(text.c_str(), 99185);
  ctx->ptx_reorder_enabled = reorder;
  ctx->ptx_reorder_sass_guided = guided;
  auto *entry = symbols->lookup_function("boundary_probe");
  entry->do_pdom();
  return entry;
}

// No timing GPU or SM/cache allocation is needed to exercise these handlers.
class ProbeCore : public core_t {
 public:
  explicit ProbeCore(kernel_info_t *kernel) : core_t(nullptr, kernel, 32, 32) {}
  void warp_exit(unsigned) override {}
  bool warp_waiting_at_barrier(unsigned) const override { return false; }
  void checkExecutionStatusAndUpdate(warp_inst_t &, unsigned, unsigned) override {}
};

void commit(uint64_t address, bool cluster = true, bool narrow = false) {
  auto *entry = parse(std::string("tcgen05.commit.cta_group::1.") +
      "mbarrier::arrive::one" + (cluster ? ".shared::cluster" : "") +
      ".b64 [addr];", narrow);
  kernel_info_t kernel(dim3(1), dim3(32), entry, 0);
  ProbeCore core(&kernel);
  // The child exits without unwinding: this probe deliberately has no GPU,
  // while the normal thread destructor updates its GPU's statistics.
  auto *thread = new ptx_thread_info(kernel);
  thread->init(nullptr, &core, 0, 0, 0, 0, true);
  thread->set_tid(dim3(0, 0, 0));
  thread->set_ntid(dim3(32, 1, 1));
  thread->set_info(entry);
  ptx_reg_t value;
  value.u64 = address;
  thread->set_reg(entry->get_symtab()->lookup("addr"), value);
  const auto *inst = entry->get_dyn_inst(entry->get_start_PC());
  flash_gpgpu_sim::handle_tcgen05_commit_inst(inst, thread);
  const auto &effect = inst->get_mbarrier_info(0);
  std::exit(effect.bar_id == 0x80 && effect.bar_count == 1 &&
                    effect.tcgen_multicast_mask == 0 ? 0 : 2);
}

TEST(Tcgen05BoundaryDeathTest, RejectsUnimplementedShiftInsteadOfNoop) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_DEATH({
    auto *entry = parse("tcgen05.shift.cta_group::1.down [addr];");
    flash_gpgpu_sim::handle_tcgen05_shift_inst(
        entry->get_dyn_inst(entry->get_start_PC()), nullptr);
  }, "tcgen05.shift.*not supported");
}

TEST(Tcgen05BoundaryDeathTest, RejectsRemoteUnicastBeforeDiscardingOwner) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_DEATH(commit(0x01000080), "remote unicast.*not supported");
}

TEST(Tcgen05BoundaryDeathTest, RejectsRemoteGenericCommitBeforeTruncation) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_DEATH(commit(shared_to_generic(1, 0x80), false),
               "remote unicast.*not supported");
}

TEST(Tcgen05BoundaryDeathTest, RejectsNonshared64BitCommitInsteadOfLowWordAlias) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_DEATH(commit(0x123400000080ull, false),
               "commit requires a shared-memory address");
}

TEST(Tcgen05Boundary, LocalCommitRetainsOffset) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(commit(0x80), ::testing::ExitedWithCode(0), "");
  EXPECT_EXIT(commit(shared_to_generic(0, 0x80), false),
              ::testing::ExitedWithCode(0), "");
}

TEST(Tcgen05Boundary, NarrowSharedOffsetIgnoresUnusedRegisterHighBits) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(commit(0x123400000080ull, true, true),
              ::testing::ExitedWithCode(0), "");
}
}  // namespace
