#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>

#include "../libcuda/gpgpu_context.h"
#include "cuda-sim/ptx_ir.h"
#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/icnt_wrapper.h"
#include "kernel_info.h"
#include "option_parser.h"
#include "stream_manager.h"

TEST(KernelStreamId, TextureSnapshotConstructorInitializesDefaultStream) {
  function_info entry(1, GPGPU_Context());
  entry.set_name("stream_id_test");
  alignas(kernel_info_t) unsigned char storage[sizeof(kernel_info_t)];
  for (unsigned char fill : {0x00, 0xa5, 0xff}) {
    SCOPED_TRACE(static_cast<unsigned>(fill));
    std::memset(storage, fill, sizeof(storage));
    auto *kernel = new (storage) kernel_info_t(
        dim3(1), dim3(32), &entry,
        std::map<std::string, const cudaArray *>(),
        std::map<std::string, const textureInfo *>());
    EXPECT_EQ(kernel->get_streamID(), 0ull);
    kernel->~kernel_info_t();
  }
}

TEST(KernelStreamId, ExplicitStreamConstructorPreservesFullWidthId) {
  function_info entry(1, GPGPU_Context());
  entry.set_name("explicit_stream_id_test");
  for (auto id : {0ull, 7ull, 0x123456789abcdef0ull}) {
    kernel_info_t kernel(dim3(1), dim3(32), &entry, id);
    EXPECT_EQ(kernel.get_streamID(), id);
  }
}

extern cudaError_t cudaLaunchInternal(const char *, gpgpu_context *);

namespace {
void CheckPtxLaunchStreams() {
  unsetenv("FLASHGPU_SASS_IR");
  unsetenv("FLASHGPU_SASS_AUTO");
  unsetenv("FLASHGPU_SASS_TIMING");
  unsetenv("PTX_SIM_MODE_FUNC");
  gpgpu_context ctx;
  gpgpu_sim_config config(&ctx);
  auto *options = option_parser_create();
  ctx.ptx_reg_options(options);
  ctx.instruction_timing.reg_options(options);
  icnt_reg_options(options);
  config.reg_options(options);
  option_parser_cfgfile(options, "gpgpusim.config");
  // SST mode lets this test service the queue explicitly, including stream 0,
  // without a background simulation thread. No instructions are executed.
  const char *args[] = {"stream-test", "-gpgpu_n_clusters", "1",
                       "-gpgpu_n_cores_per_cluster", "1", "-network_mode", "2",
                       "-SST_mode", "1"};
  option_parser_cmdline(options, sizeof(args) / sizeof(args[0]), args);
  config.init();
  exec_gpgpu_sim gpu(config, &ctx);
  gpu.gpu_sim_cycle = 0;
  auto *state = ctx.the_gpgpusim;
  state->g_the_gpu = &gpu;
  state->g_the_gpu_config = &config;
  state->the_cude_device = new _cuda_device_id(&gpu);
  state->the_context = new CUctx_st(state->the_cude_device);
  stream_manager manager(&gpu, false);
  state->g_stream_manager = &manager;
  function_info entry(1, &ctx);
  entry.set_name("stream_metadata_test");
  // Match symbol_table::add_function_decl for this synthetic PTX entry.
  entry.set_maxnt_id(0);
  entry.set_pdom();
  char host_function;
  state->the_context->register_hostFun_function(&host_function, &entry);
  CUstream_st first, second;
  manager.add_stream(&first);
  manager.add_stream(&second);
  for (CUstream_st *stream : {static_cast<CUstream_st *>(nullptr), &first, &second}) {
    const unsigned long long id = stream ? stream->get_uid() : 0;
    ctx.api->g_cuda_launch_stack.push_back(
        kernel_config(dim3(1), dim3(32), 0, stream));
    ASSERT_EQ(cudaLaunchInternal(&host_function, &ctx), cudaSuccess);
    auto op = manager.front();
    ASSERT_TRUE(op.is_kernel());
    auto *kernel = op.get_kernel();
    const unsigned uid = kernel->get_uid();
    fprintf(stderr, "stream metadata: expected=%llu actual=%llu\n",
            id, kernel->get_streamID());
    EXPECT_EQ(kernel->get_streamID(), id);
    gpu.launch(kernel);
    EXPECT_EQ(gpu.gpu_kernel_time[id].count(uid), 1u);
    // Exercise timing completion and stream retirement without simulating CTAs.
    kernel->increment_cta_id();
    gpu.gpu_sim_cycle += 10;
    gpu.set_kernel_done(kernel);
    if (gpu.gpu_kernel_time[id].count(uid)) {
      const auto &time = gpu.gpu_kernel_time.at(id).at(uid);
      EXPECT_GT(time.end_cycle, time.start_cycle);
    }
    EXPECT_TRUE(manager.check_finished_kernel());
    EXPECT_TRUE(manager.empty());
  }
  std::exit(testing::Test::HasFailure() ? 1 : 0);
}
}  // namespace

TEST(KernelStreamId, PtxLaunchPreservesStreamThroughTimingAndRetirement) {
  ASSERT_EXIT(CheckPtxLaunchStreams(), testing::ExitedWithCode(0), "");
}

TEST(KernelStreamId, TextureSnapshotPreservesExplicitStreamAndBindings) {
  function_info entry(1, GPGPU_Context());
  entry.set_name("texture_stream_id_test");
  textureInfo info{};
  // cudaArray is opaque here; the snapshot only copies pointer identity.
  const auto *array = reinterpret_cast<const cudaArray *>(&info);
  for (auto id : {0ull, 7ull, 0x123456789abcdef0ull}) {
    std::map<std::string, const cudaArray *> arrays{{"tex", array}};
    std::map<std::string, const textureInfo *> infos{{"tex", &info}};
    kernel_info_t kernel(dim3(1), dim3(32), &entry, arrays, infos, id);
    arrays.clear();
    infos.clear();
    EXPECT_EQ(kernel.get_streamID(), id);
    EXPECT_EQ(kernel.get_texarray("tex"), array);
    EXPECT_EQ(kernel.get_texinfo("tex"), &info);
  }
}
