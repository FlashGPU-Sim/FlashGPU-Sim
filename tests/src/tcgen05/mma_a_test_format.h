#pragma once
// Kind: F16, BF16, TF32, E4M3, signed I8, MXE4M3, MXFP4, NVFP4/block16.
template <unsigned Kind>
struct Format {
  static constexpr bool Scaled = Kind >= 5, Compact = Kind >= 6;
  static constexpr unsigned Bytes = Kind < 2 ? 2 : Kind == 2 ? 4 : 1;
  static constexpr unsigned K = Compact ? 64 : 32 / Bytes;
  __host__ __device__ static unsigned bits(unsigned value) {
    if (!value) return 0;
    if constexpr (Kind == 0) return value == 1 ? 0x3c00 : 0x4000;
    if constexpr (Kind == 1) return value == 1 ? 0x3f80 : 0x4000;
    if constexpr (Kind == 2) return value == 1 ? 0x3f800000 : 0x40000000;
    if constexpr (Kind == 4) return value;
    if constexpr (Compact) return value == 1 ? 2 : 4;
    return value == 1 ? 0x38 : 0x40;
  }
};
