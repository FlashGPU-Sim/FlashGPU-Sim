#pragma once

#include "../../../libcuda/gpgpu_context.h"
#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/icnt_wrapper.h"
#include "gpgpu-sim/flash/sass/runtime/runtime_adapter.h"

namespace host_parser_test {

// Use the selected production configuration and real parser/predecode without
// constructing SMs, caches, interconnect routers or a simulation thread. These
// tests never launch a kernel; allocating a timing GPU only wastes GiB of RAM
// in both positive tests and threadsafe death-test children.
inline gpgpu_context *context() {
  static gpgpu_context *ctx = [] {
    auto *result = GPGPU_Context();
    auto options = option_parser_create();
    result->ptx_reg_options(options);
    result->instruction_timing.reg_options(options);
    flash_gpgpu_sim::sass::register_runtime_options(options);
    icnt_reg_options(options);
    auto *config = new gpgpu_sim_config(result);
    config->reg_options(options);
    option_parser_cfgfile(options, "gpgpusim.config");
    config->init();
    result->ptx_parser->set_ptx_warp_size(&config->get_shader_core_config());
    option_parser_destroy(options);
    return result;
  }();
  return ctx;
}

}  // namespace host_parser_test
