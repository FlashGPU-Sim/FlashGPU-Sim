#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// Host references written directly from the PTX ISA semantics. Inputs are
// read from device memory at run time so the compiler cannot constant-fold
// the edge cases (folding assumes operand ranges the ISA does not).

struct Mods {
  bool nan;
  bool abs;
  bool xorsign;
  bool ftz;
};
Mods M(bool nan = false, bool abs = false, bool xorsign = false,
       bool ftz = false) {
  return Mods{nan, abs, xorsign, ftz};
}

// One IEEE-style lane: exp_bits/mant_bits describe the format and
// as_float maps sign-cleared bits to an order-preserving float (exact for
// f32/f16/bf16 lanes).
template <typename Bits, typename AsFloat>
Bits RefMinMaxLane(Bits a, Bits b, bool maximum, Mods mods, unsigned exp_bits,
                   unsigned mant_bits, AsFloat as_float) {
  const Bits sign_bit = Bits(1) << (exp_bits + mant_bits);
  const Bits exp_mask = ((Bits(1) << exp_bits) - 1) << mant_bits;
  const Bits mant_mask = (Bits(1) << mant_bits) - 1;
  if (mods.ftz) {
    if ((a & exp_mask) == 0 && (a & mant_mask) != 0) a &= sign_bit;
    if ((b & exp_mask) == 0 && (b & mant_mask) != 0) b &= sign_bit;
  }
  const bool xorsign = ((a & sign_bit) != 0) != ((b & sign_bit) != 0);
  if (mods.abs) {
    a &= ~sign_bit;
    b &= ~sign_bit;
  }
  const bool a_nan = (a & exp_mask) == exp_mask && (a & mant_mask) != 0;
  const bool b_nan = (b & exp_mask) == exp_mask && (b & mant_mask) != 0;
  if ((a_nan && b_nan) || (mods.nan && (a_nan || b_nan)))
    return exp_mask | mant_mask;  // canonical NaN
  Bits result;
  if (a_nan) {
    result = b;
  } else if (b_nan) {
    result = a;
  } else if ((a & ~sign_bit) == 0 && (b & ~sign_bit) == 0) {
    result = maximum ? (a & b & sign_bit) : ((a | b) & sign_bit);
  } else {
    const float fa = as_float(a & ~sign_bit);
    const float fb = as_float(b & ~sign_bit);
    const float va = (a & sign_bit) ? -fa : fa;
    const float vb = (b & sign_bit) ? -fb : fb;
    result = (maximum ? (va > vb) : (va < vb)) ? a : b;
    if (va == vb && (a & sign_bit) != (b & sign_bit))
      result = maximum ? ((a & sign_bit) ? b : a) : ((a & sign_bit) ? a : b);
  }
  if (mods.xorsign)
    result = (result & ~sign_bit) | (xorsign ? sign_bit : Bits(0));
  return result;
}

float F32FromBits(uint32_t bits) {
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}
float F16FromBits(uint16_t bits) {
  const unsigned exp = (bits >> 10) & 0x1f;
  const unsigned mant = bits & 0x3ff;
  if (exp == 0x1f) return mant ? NAN : INFINITY;
  if (exp == 0) return std::ldexp(static_cast<float>(mant), -24);
  return std::ldexp(1.0f + mant / 1024.0f, static_cast<int>(exp) - 15);
}
float Bf16FromBits(uint16_t bits) {
  return F32FromBits(static_cast<uint32_t>(bits) << 16);
}

uint32_t RefF32(uint32_t a, uint32_t b, bool max, Mods m) {
  return RefMinMaxLane<uint32_t>(a, b, max, m, 8, 23, F32FromBits);
}
uint16_t RefF16(uint16_t a, uint16_t b, bool max, Mods m) {
  return RefMinMaxLane<uint16_t>(a, b, max, m, 5, 10, F16FromBits);
}
uint16_t RefBf16(uint16_t a, uint16_t b, bool max, Mods m) {
  return RefMinMaxLane<uint16_t>(a, b, max, m, 8, 7, Bf16FromBits);
}
uint64_t RefF64(uint64_t a, uint64_t b, bool maximum) {
  // Plain min/max.f64 only (the PTX ISA defines no f64 modifiers).
  const uint64_t sign = 1ULL << 63;
  const uint64_t exp_mask = 0x7ffULL << 52;
  const uint64_t mant_mask = (1ULL << 52) - 1;
  const bool a_nan = (a & exp_mask) == exp_mask && (a & mant_mask) != 0;
  const bool b_nan = (b & exp_mask) == exp_mask && (b & mant_mask) != 0;
  // Both-NaN f64 payload is unspecified by the PTX ISA (no .NaN modifier
  // exists for f64); hardware returns the second operand.
  if (a_nan && b_nan) return b;
  if (a_nan) return b;
  if (b_nan) return a;
  if ((a & ~sign) == 0 && (b & ~sign) == 0)
    return maximum ? (a & b & sign) : ((a | b) & sign);
  const uint64_t ka = (a & sign) ? ~a : (a | sign);
  const uint64_t kb = (b & sign) ? ~b : (b | sign);
  return (maximum ? (ka > kb) : (ka < kb)) ? a : b;
}

// ---------------------------------------------------------------- kernels

__global__ void MinMaxF32Kernel(const uint32_t *in, uint32_t *out, int n) {
  const int i = threadIdx.x;
  if (i >= n) return;
  float a, b, r;
  const uint32_t abits = in[2 * i], bbits = in[2 * i + 1];
  memcpy(&a, &abits, 4);
  memcpy(&b, &bbits, 4);
  uint32_t *o = out + 10 * i;
  auto store = [&](int slot) { memcpy(&o[slot], &r, 4); };
  asm volatile("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(0);
  asm volatile("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(1);
  asm volatile("min.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(2);
  asm volatile("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(3);
  asm volatile("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(4);
  asm volatile("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(5);
  asm volatile("min.NaN.xorsign.abs.f32 %0, %1, %2;"
               : "=f"(r)
               : "f"(a), "f"(b));
  store(6);
  asm volatile("max.ftz.NaN.xorsign.abs.f32 %0, %1, %2;"
               : "=f"(r)
               : "f"(a), "f"(b));
  store(7);
  asm volatile("min.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(8);
  asm volatile("max.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  store(9);
}

__global__ void MinMaxF64Kernel(const uint64_t *in, uint64_t *out, int n) {
  const int i = threadIdx.x;
  if (i >= n) return;
  double a, b, r;
  memcpy(&a, &in[2 * i], 8);
  memcpy(&b, &in[2 * i + 1], 8);
  asm volatile("min.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
  memcpy(&out[2 * i], &r, 8);
  asm volatile("max.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
  memcpy(&out[2 * i + 1], &r, 8);
}

// Packed/scalar half lanes. in holds a in the low half, b in the high half
// of each 32-bit word for the scalar forms, and full packed operands for
// the x2 forms (two words per case).
__global__ void MinMaxHalfKernel(const uint32_t *in, uint32_t *out, int n) {
  const int i = threadIdx.x;
  if (i >= n) return;
  const uint16_t a = static_cast<uint16_t>(in[2 * i]);
  const uint16_t b = static_cast<uint16_t>(in[2 * i] >> 16);
  const uint32_t pa = in[2 * i], pb = in[2 * i + 1];
  uint16_t h;
  uint32_t w;
  uint32_t *o = out + 16 * i;
  asm volatile("min.f16 %0, %1, %2;" : "=h"(h) : "h"(a), "h"(b));
  o[0] = h;
  asm volatile("max.NaN.f16 %0, %1, %2;" : "=h"(h) : "h"(a), "h"(b));
  o[1] = h;
  asm volatile("min.NaN.xorsign.abs.f16 %0, %1, %2;"
               : "=h"(h)
               : "h"(a), "h"(b));
  o[2] = h;
  asm volatile("max.ftz.xorsign.abs.f16 %0, %1, %2;"
               : "=h"(h)
               : "h"(a), "h"(b));
  o[3] = h;
  asm volatile("min.bf16 %0, %1, %2;" : "=h"(h) : "h"(a), "h"(b));
  o[4] = h;
  asm volatile("max.NaN.bf16 %0, %1, %2;" : "=h"(h) : "h"(a), "h"(b));
  o[5] = h;
  asm volatile("min.xorsign.abs.bf16 %0, %1, %2;" : "=h"(h) : "h"(a), "h"(b));
  o[6] = h;
  asm volatile("max.NaN.xorsign.abs.bf16 %0, %1, %2;"
               : "=h"(h)
               : "h"(a), "h"(b));
  o[7] = h;
  asm volatile("min.f16x2 %0, %1, %2;" : "=r"(w) : "r"(pa), "r"(pb));
  o[8] = w;
  asm volatile("max.NaN.f16x2 %0, %1, %2;" : "=r"(w) : "r"(pa), "r"(pb));
  o[9] = w;
  asm volatile("min.ftz.NaN.xorsign.abs.f16x2 %0, %1, %2;"
               : "=r"(w)
               : "r"(pa), "r"(pb));
  o[10] = w;
  asm volatile("max.xorsign.abs.f16x2 %0, %1, %2;"
               : "=r"(w)
               : "r"(pa), "r"(pb));
  o[11] = w;
  asm volatile("min.bf16x2 %0, %1, %2;" : "=r"(w) : "r"(pa), "r"(pb));
  o[12] = w;
  asm volatile("max.NaN.bf16x2 %0, %1, %2;" : "=r"(w) : "r"(pa), "r"(pb));
  o[13] = w;
  asm volatile("min.NaN.xorsign.abs.bf16x2 %0, %1, %2;"
               : "=r"(w)
               : "r"(pa), "r"(pb));
  o[14] = w;
  asm volatile("max.xorsign.abs.bf16x2 %0, %1, %2;"
               : "=r"(w)
               : "r"(pa), "r"(pb));
  o[15] = w;
}

#if (__CUDACC_VER_MAJOR__ >= 13 ||                                 \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)) && \
    defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ >= 1000
#define TEST_THREE_INPUT_MINMAX_MODS 1
#endif

#if defined(TEST_THREE_INPUT_MINMAX_MODS)
__global__ void MinMaxThreeInputKernel(const uint32_t *in, uint32_t *out,
                                       int n) {
  const int i = threadIdx.x;
  if (i >= n) return;
  float a, b, c, r;
  memcpy(&a, &in[3 * i], 4);
  memcpy(&b, &in[3 * i + 1], 4);
  memcpy(&c, &in[3 * i + 2], 4);
  uint32_t *o = out + 4 * i;
  asm volatile("min.NaN.f32 %0, %1, %2, %3;"
               : "=f"(r)
               : "f"(a), "f"(b), "f"(c));
  memcpy(&o[0], &r, 4);
  asm volatile("max.NaN.f32 %0, %1, %2, %3;"
               : "=f"(r)
               : "f"(a), "f"(b), "f"(c));
  memcpy(&o[1], &r, 4);
  asm volatile("min.abs.f32 %0, %1, %2, %3;"
               : "=f"(r)
               : "f"(a), "f"(b), "f"(c));
  memcpy(&o[2], &r, 4);
  asm volatile("max.ftz.NaN.abs.f32 %0, %1, %2, %3;"
               : "=f"(r)
               : "f"(a), "f"(b), "f"(c));
  memcpy(&o[3], &r, 4);
}
#endif

__global__ void ScalarKernel(const uint32_t *in, uint32_t *out) {
  int o = 0;
  uint32_t r, p;
  const uint32_t a = in[0], b = in[1], c = in[2];

  // lop3 across representative LUTs.
#define LOP3(lut)                                   \
  asm volatile("lop3.b32 %0, %1, %2, %3, " #lut ";" \
               : "=r"(r)                            \
               : "r"(a), "r"(b), "r"(c));           \
  out[o++] = r
  LOP3(0x00);
  LOP3(0xff);
  LOP3(0x80);  // a & b & c
  LOP3(0xfe);  // a | b | c
  LOP3(0x96);  // a ^ b ^ c
  LOP3(0x1a);  // ((a & b) | c) ^ a
  LOP3(0x3f);
#undef LOP3
  // lop3 BoolOp forms, q from a run-time predicate, plus the sink form.
  asm volatile(
      "{\n.reg .pred %%pp;\n.reg .pred %%qq;\n"
      "setp.ne.b32 %%qq, %5, 0;\n"
      "lop3.or.b32 %0|%%pp, %2, %3, %4, 0x80, %%qq;\n"
      "selp.b32 %1, 1, 0, %%pp;\n}"
      : "=r"(r), "=r"(p)
      : "r"(a), "r"(b), "r"(c), "r"(in[3]));
  out[o++] = r;
  out[o++] = p;
  asm volatile(
      "{\n.reg .pred %%pp;\n.reg .pred %%qq;\n"
      "setp.ne.b32 %%qq, %5, 0;\n"
      "lop3.and.b32 %0|%%pp, %2, %3, %4, 0x80, %%qq;\n"
      "selp.b32 %1, 1, 0, %%pp;\n}"
      : "=r"(r), "=r"(p)
      : "r"(a), "r"(b), "r"(c), "r"(in[3]));
  out[o++] = r;
  out[o++] = p;
  asm volatile(
      "{\n.reg .pred %%pp;\n.reg .pred %%qq;\n"
      "setp.ne.b32 %%qq, %5, 0;\n"
      "lop3.or.b32 %0|%%pp, %2, %3, %4, 0x00, %%qq;\n"
      "selp.b32 %1, 1, 0, %%pp;\n}"
      : "=r"(r), "=r"(p)
      : "r"(a), "r"(b), "r"(c), "r"(in[10]));
  out[o++] = r;
  out[o++] = p;
  asm volatile(
      "{\n.reg .pred %%pp;\n.reg .pred %%qq;\n"
      "setp.ne.b32 %%qq, %5, 0;\n"
      "lop3.and.b32 %0|%%pp, %2, %3, %4, 0xff, %%qq;\n"
      "selp.b32 %1, 1, 0, %%pp;\n}"
      : "=r"(r), "=r"(p)
      : "r"(a), "r"(b), "r"(c), "r"(in[10]));
  out[o++] = r;
  out[o++] = p;
  asm volatile(
      "{\n.reg .pred %%pp;\n"
      "lop3.and.b32 _|%%pp, %1, %2, %3, 0xff, 1;\n"
      "selp.b32 %0, 1, 0, %%pp;\n}"
      : "=r"(p)
      : "r"(a), "r"(b), "r"(c));
  out[o++] = p;
  asm volatile(
      "{\n.reg .pred %%pp;\n"
      "lop3.or.b32 _|%%pp, %1, %2, %3, 0x00, 0;\n"
      "selp.b32 %0, 1, 0, %%pp;\n}"
      : "=r"(p)
      : "r"(a), "r"(b), "r"(c));
  out[o++] = p;

  // dp2a: every mode/type combination, two operand sets.
  for (int set = 0; set < 2; ++set) {
    const uint32_t da = in[4 + 3 * set], db = in[5 + 3 * set],
                   dc = in[6 + 3 * set];
#define DP2A(mode, at, bt)                                   \
  asm volatile("dp2a." mode "." at "." bt " %0, %1, %2, %3;" \
               : "=r"(r)                                     \
               : "r"(da), "r"(db), "r"(dc));                 \
  out[o++] = r
    DP2A("lo", "s32", "s32");
    DP2A("hi", "s32", "s32");
    DP2A("lo", "u32", "u32");
    DP2A("hi", "u32", "u32");
    DP2A("lo", "s32", "u32");
    DP2A("hi", "s32", "u32");
    DP2A("lo", "u32", "s32");
    DP2A("hi", "u32", "s32");
#undef DP2A
  }

  // bmsk / szext edge cases (pairs start at in[16] / in[64]).
  for (int i = 0; i < 16; ++i) {
    asm volatile("bmsk.clamp.b32 %0, %1, %2;"
                 : "=r"(r)
                 : "r"(in[16 + 2 * i]), "r"(in[17 + 2 * i]));
    out[o++] = r;
    asm volatile("bmsk.wrap.b32 %0, %1, %2;"
                 : "=r"(r)
                 : "r"(in[16 + 2 * i]), "r"(in[17 + 2 * i]));
    out[o++] = r;
  }
  for (int i = 0; i < 12; ++i) {
    asm volatile("szext.clamp.s32 %0, %1, %2;"
                 : "=r"(r)
                 : "r"(in[64 + 2 * i]), "r"(in[65 + 2 * i]));
    out[o++] = r;
    asm volatile("szext.wrap.s32 %0, %1, %2;"
                 : "=r"(r)
                 : "r"(in[64 + 2 * i]), "r"(in[65 + 2 * i]));
    out[o++] = r;
    asm volatile("szext.clamp.u32 %0, %1, %2;"
                 : "=r"(r)
                 : "r"(in[64 + 2 * i]), "r"(in[65 + 2 * i]));
    out[o++] = r;
    asm volatile("szext.wrap.u32 %0, %1, %2;"
                 : "=r"(r)
                 : "r"(in[64 + 2 * i]), "r"(in[65 + 2 * i]));
    out[o++] = r;
  }
  out[255] = o;
}

__global__ void TestpKernel(const uint32_t *in32, const uint64_t *in64,
                            uint32_t *out, int n32, int n64) {
  const int i = threadIdx.x;
  if (i < n32) {
    float f;
    memcpy(&f, &in32[i], 4);
    uint32_t acc = 0, r;
#define TESTP32(op, bit)                        \
  asm volatile("{\n.reg .pred %%pp;\ntestp." op \
               ".f32 %%pp, %1;\n"               \
               "selp.b32 %0, 1, 0, %%pp;\n}"    \
               : "=r"(r)                        \
               : "f"(f));                       \
  acc |= r << bit
    TESTP32("finite", 0);
    TESTP32("infinite", 1);
    TESTP32("number", 2);
    TESTP32("notanumber", 3);
    TESTP32("normal", 4);
    TESTP32("subnormal", 5);
#undef TESTP32
    out[i] = acc;
  }
  if (i < n64) {
    double d;
    memcpy(&d, &in64[i], 8);
    uint32_t acc = 0, r;
#define TESTP64(op, bit)                        \
  asm volatile("{\n.reg .pred %%pp;\ntestp." op \
               ".f64 %%pp, %1;\n"               \
               "selp.b32 %0, 1, 0, %%pp;\n}"    \
               : "=r"(r)                        \
               : "d"(d));                       \
  acc |= r << bit
    TESTP64("finite", 0);
    TESTP64("infinite", 1);
    TESTP64("number", 2);
    TESTP64("notanumber", 3);
    TESTP64("normal", 4);
    TESTP64("subnormal", 5);
#undef TESTP64
    out[n32 + i] = acc;
  }
}

__global__ void PolicySleepKernel(const uint32_t *in, uint32_t *out) {
  // nanosleep: register and immediate forms; execution must continue.
  asm volatile("nanosleep.u32 %0;" ::"r"(in[0]));
  asm volatile("nanosleep.u32 100;");
  out[0] = 0x5eed0001u;

  uint64_t policy_a, policy_b, policy_c, policy_d, policy_e, policy_f;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;"
               : "=l"(policy_a));
  asm volatile(
      "createpolicy.fractional.L2::evict_first.L2::evict_unchanged.b64 %0, "
      "0.5;"
      : "=l"(policy_b));
  float fraction;
  memcpy(&fraction, &in[1], 4);
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;"
               : "=l"(policy_c)
               : "f"(fraction));
  asm volatile("createpolicy.fractional.L2::evict_unchanged.b64 %0;"
               : "=l"(policy_d));
  asm volatile(
      "createpolicy.range.L2::evict_last.L2::evict_first.b64 %0, "
      "[%1], 1024, 4096;"
      : "=l"(policy_e)
      : "l"(reinterpret_cast<uint64_t>(in)));
  asm volatile("createpolicy.range.global.L2::evict_last.b64 %0, [%1], %2, %3;"
               : "=l"(policy_f)
               : "l"(reinterpret_cast<uint64_t>(in)), "r"(in[2]), "r"(in[3]));
  uint64_t access_property = (static_cast<uint64_t>(in[4]) << 32) | in[5];
  uint64_t policy_cvt;
  asm volatile("createpolicy.cvt.L2.b64 %0, %1;"
               : "=l"(policy_cvt)
               : "l"(access_property));

  out[1] = policy_a != 0;
  out[2] = policy_b != 0;
  out[3] = policy_c != 0;
  out[4] = policy_d != 0;
  out[5] = policy_e != 0;
  out[6] = policy_f != 0;
  out[7] = policy_a != policy_b;  // distinct priorities, distinct policies
  out[8] = static_cast<uint32_t>(policy_cvt);
  out[9] = static_cast<uint32_t>(policy_cvt >> 32);

  // The policy must be consumable by a cache-hint load.
  uint32_t loaded;
  asm volatile("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;"
               : "=r"(loaded)
               : "l"(reinterpret_cast<uint64_t>(in + 6)), "l"(policy_a));
  out[10] = loaded;
  asm volatile("st.global.wt.L2::cache_hint.b32 [%0], %1, %2;" ::"l"(
                   reinterpret_cast<uint64_t>(out + 11)),
               "r"(in[6]), "l"(policy_e));
}

// ---------------------------------------------------------------- helpers

template <typename T>
std::vector<T> RunKernel(void (*kernel)(const T *, T *, int),
                         const std::vector<T> &input, int cases,
                         int outputs_per_case) {
  T *d_in = nullptr, *d_out = nullptr;
  std::vector<T> output(cases * outputs_per_case);
  EXPECT_EQ(cudaSuccess, cudaMalloc(&d_in, input.size() * sizeof(T)));
  EXPECT_EQ(cudaSuccess, cudaMalloc(&d_out, output.size() * sizeof(T)));
  EXPECT_EQ(cudaSuccess,
            cudaMemcpy(d_in, input.data(), input.size() * sizeof(T),
                       cudaMemcpyHostToDevice));
  kernel<<<1, cases>>>(d_in, d_out, cases);
  EXPECT_EQ(cudaSuccess, cudaGetLastError());
  EXPECT_EQ(cudaSuccess,
            cudaMemcpy(output.data(), d_out, output.size() * sizeof(T),
                       cudaMemcpyDeviceToHost));
  EXPECT_EQ(cudaSuccess, cudaFree(d_out));
  EXPECT_EQ(cudaSuccess, cudaFree(d_in));
  return output;
}

uint32_t RefLop3(uint32_t a, uint32_t b, uint32_t c, uint32_t lut) {
  uint32_t d = 0;
  for (int i = 0; i < 32; ++i) {
    const unsigned idx =
        (((a >> i) & 1u) << 2) | (((b >> i) & 1u) << 1) | ((c >> i) & 1u);
    d |= ((lut >> idx) & 1u) << i;
  }
  return d;
}

uint32_t RefDp2a(uint32_t a, uint32_t b, uint32_t c, bool hi, bool a_signed,
                 bool b_signed) {
  int64_t sum = static_cast<int32_t>(c);
  for (int i = 0; i < 2; ++i) {
    const uint32_t half = (a >> (16 * i)) & 0xffffu;
    const int64_t va = a_signed
                           ? static_cast<int64_t>(static_cast<int16_t>(half))
                           : static_cast<int64_t>(half);
    const uint32_t byte = (b >> (8 * ((hi ? 2 : 0) + i))) & 0xffu;
    const int64_t vb = b_signed
                           ? static_cast<int64_t>(static_cast<int8_t>(byte))
                           : static_cast<int64_t>(byte);
    sum += va * vb;
  }
  return static_cast<uint32_t>(sum);
}

uint32_t RefBmsk(uint32_t a, uint32_t b, bool clamp) {
  const uint32_t a1 = a & 0x1fu, b1 = b & 0x1fu, sum = a1 + b1;
  uint32_t mask0 = ~0u << a1;
  uint32_t mask1 = sum >= 32 ? 0u : (~0u << sum);
  bool pos_ovf = false, width_ovf = false;
  if (clamp) {
    if (a >= 32) {
      pos_ovf = true;
      mask0 = 0;
    }
    if (b >= 32) width_ovf = true;
  }
  if (sum >= 32 || pos_ovf || width_ovf)
    mask1 = 0;
  else if (b1 == 0)
    mask1 = ~0u;
  return mask0 & ~mask1;
}

uint32_t RefSzext(uint32_t a, uint32_t b, bool clamp, bool is_signed) {
  const uint32_t b1 = b & 0x1fu;
  const bool too_large = b >= 32 && clamp;
  const uint32_t mask = too_large ? 0u : (~0u << b1);
  const bool sign =
      b1 != 0 && !too_large && is_signed && (((a >> (b1 - 1)) & 1u) != 0);
  return (a & ~mask) | (sign ? mask : 0u);
}

uint32_t RefTestp(bool zero, bool subnormal, bool infinite, bool nan) {
  uint32_t acc = 0;
  if (!infinite && !nan) acc |= 1u << 0;                          // finite
  if (infinite) acc |= 1u << 1;                                   // infinite
  if (!nan) acc |= 1u << 2;                                       // number
  if (nan) acc |= 1u << 3;                                        // notanumber
  if (zero || (!subnormal && !infinite && !nan)) acc |= 1u << 4;  // normal
  if (subnormal) acc |= 1u << 5;                                  // subnormal
  return acc;
}

}  // namespace

TEST(ScalarOpcodesMinMax, F32Modifiers) {
  const uint32_t pairs[][2] = {
      {0x3f800000, 0x40000000},  // 1, 2
      {0xbf800000, 0xc0000000},  // -1, -2
      {0x3f800000, 0xc0000000},  // 1, -2
      {0x7fc00001, 0x3f800000},  // NaN payload, 1
      {0x3f800000, 0xffc12345},  // 1, -NaN payload
      {0x7fc00001, 0xffc12345},  // NaN, -NaN
      {0x00000000, 0x80000000},  // +0, -0
      {0x80000000, 0x00000000},  // -0, +0
      {0x00000001, 0x00000000},  // subnormal, +0
      {0x80000002, 0x80000000},  // -subnormal, -0
      {0x007fffff, 0x00800000},  // max subnormal, min normal
      {0x7f800000, 0x3f800000},  // +inf, 1
      {0xff800000, 0x7f800000},  // -inf, +inf
      {0xbf800000, 0x3f800000},  // -1, 1 (equal magnitudes)
  };
  constexpr int n = sizeof(pairs) / sizeof(pairs[0]);
  std::vector<uint32_t> input;
  for (auto &pr : pairs) {
    input.push_back(pr[0]);
    input.push_back(pr[1]);
  }
  const auto out = RunKernel<uint32_t>(MinMaxF32Kernel, input, n, 10);
  const struct {
    bool max;
    Mods mods;
  } forms[10] = {
      {false, M()},      // min
      {true, M()},       // max
      {false, M(true)},  // min.NaN
      {true, M(true)},   // max.NaN
      {false, M(false, true, true)},
      {true, M(false, true, true)},
      {false, M(true, true, true)},
      {true, M(true, true, true, true)},
      {false, M(false, false, false, true)},
      {true, M(false, false, false, true)},
  };
  for (int i = 0; i < n; ++i)
    for (int f = 0; f < 10; ++f)
      EXPECT_EQ(RefF32(pairs[i][0], pairs[i][1], forms[f].max, forms[f].mods),
                out[10 * i + f])
          << "case " << i << " form " << f;
}

TEST(ScalarOpcodesMinMax, F64Plain) {
  const uint64_t pairs[][2] = {
      {0x3ff0000000000000ULL, 0x4000000000000000ULL},
      {0xbff0000000000000ULL, 0xc000000000000000ULL},
      {0x7ff8000000000001ULL, 0x3ff0000000000000ULL},  // NaN, 1
      {0x3ff0000000000000ULL, 0xfff8123456789abcULL},  // 1, -NaN
      {0x7ff8000000000001ULL, 0xfff8000000000002ULL},  // NaN, -NaN
      {0x0000000000000000ULL, 0x8000000000000000ULL},  // +0, -0
      {0x8000000000000000ULL, 0x0000000000000000ULL},  // -0, +0
      {0x0000000000000001ULL, 0x0000000000000000ULL},  // subnormal, +0
      {0x7ff0000000000000ULL, 0xfff0000000000000ULL},  // +inf, -inf
      // Magnitudes that round to the same f32 must still order by f64.
      {0x3ff0000000000001ULL, 0x3ff0000000000002ULL},
  };
  constexpr int n = sizeof(pairs) / sizeof(pairs[0]);
  std::vector<uint64_t> input;
  for (auto &pr : pairs) {
    input.push_back(pr[0]);
    input.push_back(pr[1]);
  }
  const auto out = RunKernel<uint64_t>(MinMaxF64Kernel, input, n, 2);
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(RefF64(pairs[i][0], pairs[i][1], false), out[2 * i]) << i;
    EXPECT_EQ(RefF64(pairs[i][0], pairs[i][1], true), out[2 * i + 1]) << i;
  }
}

TEST(ScalarOpcodesMinMax, HalfAndPackedModifiers) {
  // Each case: scalar a/b in word 0 halves; packed operands are word 0 and
  // word 1 (so packed lanes cross-check both halves of both formats).
  const uint32_t cases[][2] = {
      {0x3c007e01, 0xbc003c00},  // NaN/1 lanes
      {0x80000000, 0x00008000},  // signed zeros
      {0x00010002, 0x00000000},  // subnormals vs zero
      {0xc000bc00, 0x40003c00},  // negatives / positives
      {0x7c00fc00, 0x3c00bc00},  // infinities
      {0x7e01fe01, 0x7d55fd55},  // NaNs both lanes
  };
  constexpr int n = sizeof(cases) / sizeof(cases[0]);
  std::vector<uint32_t> input;
  for (auto &cs : cases) {
    input.push_back(cs[0]);
    input.push_back(cs[1]);
  }
  const auto out = RunKernel<uint32_t>(MinMaxHalfKernel, input, n, 16);
  auto packed = [](uint32_t a, uint32_t b, bool max, Mods m, bool bf16) {
    auto lane = [&](uint16_t x, uint16_t y) {
      return bf16 ? RefBf16(x, y, max, m) : RefF16(x, y, max, m);
    };
    return (static_cast<uint32_t>(lane(a >> 16, b >> 16)) << 16) |
           lane(static_cast<uint16_t>(a), static_cast<uint16_t>(b));
  };
  for (int i = 0; i < n; ++i) {
    const uint16_t a = static_cast<uint16_t>(cases[i][0]);
    const uint16_t b = static_cast<uint16_t>(cases[i][0] >> 16);
    const uint32_t pa = cases[i][0], pb = cases[i][1];
    const uint32_t *o = &out[16 * i];
    EXPECT_EQ(RefF16(a, b, false, M()), o[0]) << i;
    EXPECT_EQ(RefF16(a, b, true, M(true)), o[1]) << i;
    EXPECT_EQ(RefF16(a, b, false, M(true, true, true)), o[2]) << i;
    EXPECT_EQ(RefF16(a, b, true, M(false, true, true, true)), o[3]) << i;
    EXPECT_EQ(RefBf16(a, b, false, M()), o[4]) << i;
    EXPECT_EQ(RefBf16(a, b, true, M(true)), o[5]) << i;
    EXPECT_EQ(RefBf16(a, b, false, M(false, true, true)), o[6]) << i;
    EXPECT_EQ(RefBf16(a, b, true, M(true, true, true)), o[7]) << i;
    EXPECT_EQ(packed(pa, pb, false, M(), false), o[8]) << i;
    EXPECT_EQ(packed(pa, pb, true, M(true), false), o[9]) << i;
    EXPECT_EQ(packed(pa, pb, false, M(true, true, true, true), false), o[10])
        << i;
    EXPECT_EQ(packed(pa, pb, true, M(false, true, true), false), o[11]) << i;
    EXPECT_EQ(packed(pa, pb, false, M(), true), o[12]) << i;
    EXPECT_EQ(packed(pa, pb, true, M(true), true), o[13]) << i;
    EXPECT_EQ(packed(pa, pb, false, M(true, true, true), true), o[14]) << i;
    EXPECT_EQ(packed(pa, pb, true, M(false, true, true), true), o[15]) << i;
  }
}

TEST(ScalarOpcodesMinMax, ThreeInputModifiers) {
#if defined(TEST_THREE_INPUT_MINMAX_MODS)
  const uint32_t triples[][3] = {
      {0x3f800000, 0x40000000, 0x40400000},
      {0x7fc00001, 0x3f800000, 0x40000000},  // NaN first
      {0x3f800000, 0x7fc00001, 0x40000000},  // NaN middle
      {0xbf800000, 0xc0000000, 0x3f800000},  // abs picks 1
      {0x00000001, 0x80000000, 0x00000000},  // subnormal + zeros, ftz
      {0x7fc00001, 0xffc12345, 0x7fc00002},  // all NaN
  };
  constexpr int n = sizeof(triples) / sizeof(triples[0]);
  std::vector<uint32_t> input;
  for (auto &t : triples)
    for (uint32_t v : t) input.push_back(v);
  const auto out = RunKernel<uint32_t>(MinMaxThreeInputKernel, input, n, 4);
  for (int i = 0; i < n; ++i) {
    const uint32_t a = triples[i][0], b = triples[i][1], c = triples[i][2];
    EXPECT_EQ(RefF32(RefF32(a, b, false, M(true)), c, false, M(true)),
              out[4 * i])
        << i;
    EXPECT_EQ(RefF32(RefF32(a, b, true, M(true)), c, true, M(true)),
              out[4 * i + 1])
        << i;
    EXPECT_EQ(
        RefF32(RefF32(a, b, false, M(false, true)), c, false, M(false, true)),
        out[4 * i + 2])
        << i;
    const Mods m = M(true, true, false, true);
    EXPECT_EQ(RefF32(RefF32(a, b, true, m), c, true, m), out[4 * i + 3]) << i;
  }
#else
  GTEST_SKIP() << "Three-input FP32 min/max requires CUDA 12.9+ and SM100+.";
#endif
}

TEST(ScalarOpcodesMinMax, Lop3Dp2aBmskSzext) {
  std::vector<uint32_t> input(128, 0);
  input[0] = 0xdeadbeefu;
  input[1] = 0x0f0f3c3cu;
  input[2] = 0x12345678u;
  input[3] = 1;  // q = true
  // dp2a sets: (a, b, c)
  input[4] = (3u << 16) | static_cast<uint16_t>(-2);
  input[5] = 0x04030201u;
  input[6] = 100;
  input[7] = 0xffffffffu;
  input[8] = 0x80ff7f01u;
  input[9] = 0xfffffff0u;
  const uint32_t bmsk_cases[16][2] = {
      {0, 0},  {0, 32}, {0, 33},  {1, 2},  {31, 1}, {31, 2},
      {32, 1}, {33, 5}, {5, 0},   {5, 32}, {5, 33}, {0xffffffffu, 0xffffffffu},
      {30, 4}, {0, 1},  {17, 15}, {17, 16}};
  for (int i = 0; i < 16; ++i) {
    input[16 + 2 * i] = bmsk_cases[i][0];
    input[17 + 2 * i] = bmsk_cases[i][1];
  }
  const uint32_t szext_cases[12][2] = {
      {0x80, 8},         {0x7f, 8},         {0xff, 0},
      {0x80000000u, 32}, {0x80, 33},        {0x80, 40},
      {0xffffffffu, 1},  {0x1, 1},          {0xdeadbeefu, 16},
      {0xdeadbeefu, 31}, {0xdeadbeefu, 32}, {0xdeadbeefu, 63}};
  for (int i = 0; i < 12; ++i) {
    input[64 + 2 * i] = szext_cases[i][0];
    input[65 + 2 * i] = szext_cases[i][1];
  }

  uint32_t *d_in = nullptr, *d_out = nullptr;
  std::vector<uint32_t> out(256, 0);
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d_in, input.size() * 4));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, out.size() * 4));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(d_in, input.data(), input.size() * 4,
                                    cudaMemcpyHostToDevice));
  ScalarKernel<<<1, 1>>>(d_in, d_out);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(out.data(), d_out, out.size() * 4,
                                    cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(d_out));
  ASSERT_EQ(cudaSuccess, cudaFree(d_in));

  int o = 0;
  const uint32_t a = input[0], b = input[1], c = input[2];
  for (uint32_t lut : {0x00u, 0xffu, 0x80u, 0xfeu, 0x96u, 0x1au, 0x3fu})
    EXPECT_EQ(RefLop3(a, b, c, lut), out[o++]) << "lut " << lut;
  const uint32_t lop3_and = RefLop3(a, b, c, 0x80);
  EXPECT_EQ(lop3_and, out[o++]);
  EXPECT_EQ((lop3_and != 0) || true, out[o++] != 0);  // .or, q = true
  EXPECT_EQ(lop3_and, out[o++]);
  EXPECT_EQ((lop3_and != 0) && true, out[o++] != 0);  // .and, q = true
  EXPECT_EQ(0u, out[o++]);
  EXPECT_EQ(false, out[o++] != 0);  // .or, lut 0, q = false
  EXPECT_EQ(0xffffffffu, out[o++]);
  EXPECT_EQ(false, out[o++] != 0);  // .and, lut ff, q = false
  EXPECT_EQ(RefLop3(a, b, c, 0xff) != 0, out[o++] != 0);  // sink .and, q = 1
  EXPECT_EQ(false, out[o++] != 0);                        // sink .or, q = 0

  for (int set = 0; set < 2; ++set) {
    const uint32_t da = input[4 + 3 * set], db = input[5 + 3 * set],
                   dc = input[6 + 3 * set];
    const struct {
      bool hi, as, bs;
    } forms[8] = {{false, true, true},   {true, true, true},
                  {false, false, false}, {true, false, false},
                  {false, true, false},  {true, true, false},
                  {false, false, true},  {true, false, true}};
    for (auto f : forms)
      EXPECT_EQ(RefDp2a(da, db, dc, f.hi, f.as, f.bs), out[o++])
          << "set " << set;
  }
  for (auto &cs : bmsk_cases) {
    EXPECT_EQ(RefBmsk(cs[0], cs[1], true), out[o++]) << cs[0] << "," << cs[1];
    EXPECT_EQ(RefBmsk(cs[0], cs[1], false), out[o++]) << cs[0] << "," << cs[1];
  }
  for (auto &cs : szext_cases) {
    EXPECT_EQ(RefSzext(cs[0], cs[1], true, true), out[o++]);
    EXPECT_EQ(RefSzext(cs[0], cs[1], false, true), out[o++]);
    EXPECT_EQ(RefSzext(cs[0], cs[1], true, false), out[o++]);
    EXPECT_EQ(RefSzext(cs[0], cs[1], false, false), out[o++]);
  }
  EXPECT_EQ(o, static_cast<int>(out[255]));
}

TEST(ScalarOpcodesMinMax, TestpClasses) {
  const uint32_t vals32[] = {0x00000000, 0x80000000, 0x00000001, 0x80000001,
                             0x007fffff, 0x00800000, 0x3f800000, 0x7f800000,
                             0xff800000, 0x7fc00000, 0xffc12345};
  const uint64_t vals64[] = {
      0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL,
      0x000fffffffffffffULL, 0x0010000000000000ULL, 0x3ff0000000000000ULL,
      0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000000000ULL};
  constexpr int n32 = sizeof(vals32) / sizeof(vals32[0]);
  constexpr int n64 = sizeof(vals64) / sizeof(vals64[0]);
  uint32_t *d32 = nullptr, *d_out = nullptr;
  uint64_t *d64 = nullptr;
  std::vector<uint32_t> out(n32 + n64, 0);
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d32, sizeof(vals32)));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d64, sizeof(vals64)));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, out.size() * 4));
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(d32, vals32, sizeof(vals32), cudaMemcpyHostToDevice));
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(d64, vals64, sizeof(vals64), cudaMemcpyHostToDevice));
  TestpKernel<<<1, 32>>>(d32, d64, d_out, n32, n64);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess, cudaMemcpy(out.data(), d_out, out.size() * 4,
                                    cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(d_out));
  ASSERT_EQ(cudaSuccess, cudaFree(d64));
  ASSERT_EQ(cudaSuccess, cudaFree(d32));
  for (int i = 0; i < n32; ++i) {
    const uint32_t exp = (vals32[i] >> 23) & 0xff;
    const uint32_t mant = vals32[i] & 0x7fffff;
    EXPECT_EQ(RefTestp(exp == 0 && mant == 0, exp == 0 && mant != 0,
                       exp == 0xff && mant == 0, exp == 0xff && mant != 0),
              out[i])
        << i;
  }
  for (int i = 0; i < n64; ++i) {
    const uint64_t exp = (vals64[i] >> 52) & 0x7ff;
    const uint64_t mant = vals64[i] & ((1ULL << 52) - 1);
    EXPECT_EQ(RefTestp(exp == 0 && mant == 0, exp == 0 && mant != 0,
                       exp == 0x7ff && mant == 0, exp == 0x7ff && mant != 0),
              out[n32 + i])
        << i;
  }
}

TEST(ScalarOpcodesMinMax, CreatePolicyAndNanosleep) {
  // in[0] sleep ns, in[1] fraction bits (0.25f), in[2..3] range sizes,
  // in[4..5] access property, in[6] payload for cache-hint load/store.
  const uint32_t input[8] = {100,        0x3e800000, 1024,       4096,
                             0x11223344, 0x55667788, 0xcafef00d, 0};
  uint32_t *d_in = nullptr, *d_out = nullptr;
  uint32_t out[16] = {};
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d_in, sizeof(input)));
  ASSERT_EQ(cudaSuccess, cudaMalloc(&d_out, sizeof(out)));
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(d_in, input, sizeof(input), cudaMemcpyHostToDevice));
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(d_out, out, sizeof(out), cudaMemcpyHostToDevice));
  PolicySleepKernel<<<1, 1>>>(d_in, d_out);
  ASSERT_EQ(cudaSuccess, cudaGetLastError());
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaFree(d_out));
  ASSERT_EQ(cudaSuccess, cudaFree(d_in));
  EXPECT_EQ(0x5eed0001u, out[0]);  // nanosleep forms executed and returned
  for (int i = 1; i <= 7; ++i) EXPECT_EQ(1u, out[i]) << i;
  EXPECT_EQ(input[5], out[8]);   // createpolicy.cvt passes the property
  EXPECT_EQ(input[4], out[9]);   // through unchanged
  EXPECT_EQ(input[6], out[10]);  // cache-hint load returned the payload
  EXPECT_EQ(input[6], out[11]);  // cache-hint store wrote the payload
}
