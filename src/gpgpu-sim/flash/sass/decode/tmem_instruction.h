#pragma once
#include <string>

namespace flash_gpgpu_sim {
namespace sass {
struct tmem_transfer_layout {
  unsigned words = 0;
  unsigned lanes = 32;
  unsigned bits = 32;
  int half = -1;
  bool packed = false;
};
// Exact SM100 native spellings emitted by ptxas. Width counts repetitions;
// register count additionally depends on the datapath shape.
inline tmem_transfer_layout decode_tmem_transfer(const std::string &opcode) {
  tmem_transfer_layout result;
  if (opcode.compare(0, 4, "LDTM") && opcode.compare(0, 4, "STTM"))
    return result;
  std::string suffix = opcode.substr(4);
  const std::string pack = opcode[0] == 'S' ? ".EXPAND16BIT" : ".PACK16BIT";
  if (suffix.size() >= pack.size() &&
      suffix.compare(suffix.size() - pack.size(), pack.size(), pack) == 0) {
    result.packed = true;
    suffix.resize(suffix.size() - pack.size());
  }
  for (const char *shape : {".16dp32bit_t0_t15", ".16dp32bit_t16_t31",
                            ".16dp64bit", ".16dp128bit", ".16dp256bit"}) {
    const std::string prefix(shape);
    if (suffix.compare(0, prefix.size(), prefix) == 0) {
      result.lanes = 16;
      result.half = prefix == ".16dp32bit_t0_t15"    ? 0
                    : prefix == ".16dp32bit_t16_t31" ? 1
                                                     : -1;
      result.bits = prefix == ".16dp64bit"    ? 64
                    : prefix == ".16dp128bit" ? 128
                    : prefix == ".16dp256bit" ? 256
                                              : 32;
      suffix.erase(0, prefix.size());
      break;
    }
  }
  const unsigned multiplier = result.bits >= 64 ? result.bits / 64 : 1;
  for (unsigned repeat = 1; repeat * multiplier <= 128; repeat *= 2) {
    const auto width =
        repeat == 1 ? std::string() : ".x" + std::to_string(repeat);
    if (suffix == width) {
      result.words = repeat * multiplier;
      break;
    }
  }
  return result;
}
inline int tmem_transfer_half(const std::string &opcode) {
  return decode_tmem_transfer(opcode).half;
}
inline unsigned tmem_packed_transfer_words(const std::string &opcode) {
  const auto layout = decode_tmem_transfer(opcode);
  return layout.packed ? layout.words : 0;
}
inline unsigned tmem_transfer_words(const std::string &opcode) {
  return decode_tmem_transfer(opcode).words;
}
} // namespace sass
} // namespace flash_gpgpu_sim
