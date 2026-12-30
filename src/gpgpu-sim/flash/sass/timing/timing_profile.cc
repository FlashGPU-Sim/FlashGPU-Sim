#include "../../panic.h"
#include "timing_projection.h"
#include <sstream>

namespace flash_gpgpu_sim {
namespace sass {
namespace {
template <size_t Size>
std::array<unsigned, Size> parse_table(const char *text, const char *name,
                                       bool allow_broadcast = false) {
  if (text == nullptr)
    panic(std::string("missing SASS timing option ") + name);

  std::array<unsigned, Size> result{};
  std::istringstream input(text);
  for (size_t index = 0; index < Size; ++index) {
    unsigned value = 0;
    if (!(input >> value) || value == 0)
      panic(std::string("invalid SASS timing option ") + name + ": " + text);
    result[index] = value;
    if (index + 1 == Size)
      break;
    char separator = 0;
    if (!(input >> separator) || separator != ',') {
      if (allow_broadcast && index == 0 && input.eof()) {
        result.fill(result[0]);
        return result;
      }
      panic(std::string("invalid SASS timing option ") + name + ": " + text);
    }
  }
  input >> std::ws;
  if (!input.eof())
    panic(std::string("invalid SASS timing option ") + name + ": " + text);
  return result;
}

unsigned parse_scalar(const char *text, const char *name) {
  return parse_table<1>(text, name)[0];
}

template <size_t Size>
void validate_pipeline(const std::array<unsigned, Size> &latency,
                       const std::array<unsigned, Size> &initiation,
                       const char *name) {
  for (size_t index = 0; index < Size; ++index) {
    if (initiation[index] > latency[index])
      panic(std::string("SASS timing initiation exceeds latency for ") + name);
  }
}

} // namespace

timing_profile parse_timing_profile(const timing_profile_options &options) {
  timing_profile result;
  result.integer_latency =
      parse_table<6>(options.integer_latency, "integer latency");
  result.integer_initiation =
      parse_table<6>(options.integer_initiation, "integer initiation");
  result.fp32_latency = parse_table<5>(options.fp32_latency, "fp32 latency");
  result.fp32_initiation =
      parse_table<5>(options.fp32_initiation, "fp32 initiation");
  result.sfu_latency = parse_scalar(options.sfu_latency, "sfu latency");
  result.sfu_initiation =
      parse_scalar(options.sfu_initiation, "sfu initiation");
  result.tensor_latency =
      parse_table<7>(options.tensor_latency, "tensor latency", true);
  result.tensor_initiation =
      parse_table<7>(options.tensor_initiation, "tensor initiation", true);
  if (options.wgmma_ss_latency != nullptr)
    result.wgmma_ss_latency =
        parse_table<4>(options.wgmma_ss_latency, "WGMMA SS latency");
  if (options.wgmma_rs_latency != nullptr)
    result.wgmma_rs_latency =
        parse_table<4>(options.wgmma_rs_latency, "WGMMA RS latency");
  if (options.wgmma_ss_initiation != nullptr)
    result.wgmma_ss_initiation =
        parse_table<4>(options.wgmma_ss_initiation, "WGMMA SS initiation");
  if (options.wgmma_rs_initiation != nullptr)
    result.wgmma_rs_initiation =
        parse_table<4>(options.wgmma_rs_initiation, "WGMMA RS initiation");
  if (options.wgmma_ss_completion != nullptr)
    result.wgmma_ss_completion =
        parse_table<4>(options.wgmma_ss_completion, "WGMMA SS completion");
  if (options.wgmma_rs_completion != nullptr)
    result.wgmma_rs_completion =
        parse_table<4>(options.wgmma_rs_completion, "WGMMA RS completion");
  if (options.wgmma_int_ss_completion != nullptr)
    result.wgmma_int_ss_completion = parse_table<4>(
        options.wgmma_int_ss_completion, "integer WGMMA SS completion");
  if (options.wgmma_int_rs_completion != nullptr)
    result.wgmma_int_rs_completion = parse_table<4>(
        options.wgmma_int_rs_completion, "integer WGMMA RS completion");
  if (options.wgmma_compute_throughput != nullptr)
    result.wgmma_compute_throughput = parse_table<5>(
        options.wgmma_compute_throughput, "WGMMA compute throughput");
  result.tma_latency = parse_scalar(options.tma_latency, "TMA latency");
  result.tma_initiation =
      parse_scalar(options.tma_initiation, "TMA initiation");
  result.cp_async_latency =
      parse_scalar(options.cp_async_latency, "cp.async latency");
  result.cp_async_initiation =
      parse_scalar(options.cp_async_initiation, "cp.async initiation");
  result.cp_async_commit_latency =
      parse_scalar(options.cp_async_commit_latency, "cp.async commit latency");
  result.cp_async_commit_initiation = parse_scalar(
      options.cp_async_commit_initiation, "cp.async commit initiation");
  result.cp_async_wait_latency =
      parse_scalar(options.cp_async_wait_latency, "cp.async wait latency");
  result.cp_async_wait_initiation = parse_scalar(
      options.cp_async_wait_initiation, "cp.async wait initiation");

  validate_pipeline(result.integer_latency, result.integer_initiation,
                    "integer pipeline");
  validate_pipeline(result.fp32_latency, result.fp32_initiation,
                    "fp32 pipeline");
  if (result.sfu_initiation > result.sfu_latency)
    panic("SASS timing initiation exceeds latency for sfu pipeline");
  validate_pipeline(result.tensor_latency, result.tensor_initiation,
                    "tensor pipeline");
  validate_pipeline(result.wgmma_ss_latency, result.wgmma_ss_initiation,
                    "WGMMA SS pipeline");
  validate_pipeline(result.wgmma_rs_latency, result.wgmma_rs_initiation,
                    "WGMMA RS pipeline");
  if (result.tma_initiation > result.tma_latency)
    panic("SASS timing initiation exceeds latency for TMA pipeline");
  if (result.cp_async_initiation > result.cp_async_latency ||
      result.cp_async_commit_initiation > result.cp_async_commit_latency ||
      result.cp_async_wait_initiation > result.cp_async_wait_latency)
    panic("SASS timing initiation exceeds latency for cp.async pipeline");
  return result;
}

} // namespace sass
} // namespace flash_gpgpu_sim
