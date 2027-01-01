#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace flash_gpgpu_sim {
enum class tcgen05_collector_op { discard, fill, use, lastuse };
inline bool tcgen05_collector_reuses(tcgen05_collector_op op) {
  return op == tcgen05_collector_op::use || op == tcgen05_collector_op::lastuse;
}
struct tcgen05_ws_collector_control {
  unsigned slot = 0;
  tcgen05_collector_op op = tcgen05_collector_op::discard;
  bool reuses() const { return tcgen05_collector_reuses(op); }
};
struct tcgen05_ws_signature {
  unsigned n, k, format;
  bool transpose;
  unsigned max_shift = 0;
  bool integer = false;
  bool operator==(const tcgen05_ws_signature &other) const {
    return n == other.n && k == other.k && format == other.format &&
           transpose == other.transpose && max_shift == other.max_shift &&
           integer == other.integer;
  }
};

// Raw operand banks, CTA-local and separated by issuing thread. The owning
// TMEM scope clears both A and WS B banks at CTA retirement/reset.
template <typename Signature, unsigned Slots> class tcgen05_operand_collectors {
public:
  template <typename T>
  bool apply(unsigned owner, unsigned slot, tcgen05_collector_op op,
             Signature signature, std::size_t size, std::vector<T> &values) {
    if (slot >= Slots || !size)
      return false;
    auto found = banks_.find(owner);
    if (tcgen05_collector_reuses(op)) {
      if (found == banks_.end())
        return false;
      auto &entry = found->second[slot];
      if (!entry.valid || entry.bytes != sizeof(T) ||
          !(entry.signature == signature))
        return false;
      values.assign(entry.values.begin(), entry.values.end());
      if (op == tcgen05_collector_op::lastuse)
        entry = {};
      return true;
    }
    if (op == tcgen05_collector_op::fill) {
      if (values.size() != size)
        return false;
      banks_[owner][slot] = {
          true, signature, sizeof(T), {values.begin(), values.end()}};
      return true;
    }
    if (op != tcgen05_collector_op::discard)
      return false;
    if (found != banks_.end())
      found->second[slot] = {};
    return true;
  }

private:
  struct entry {
    bool valid = false;
    Signature signature{};
    unsigned bytes = 0;
    std::vector<uint32_t> values;
  };
  std::map<unsigned, std::array<entry, Slots>> banks_;
};
class tcgen05_ws_collectors {
public:
  template <typename T>
  bool apply(unsigned owner, tcgen05_ws_collector_control control,
             tcgen05_ws_signature signature, std::vector<T> &values) {
    if (!signature.n || !signature.k ||
        (!control.reuses() &&
         values.size() !=
             std::size_t(signature.n + signature.max_shift) * signature.k))
      return false;
    return banks_.apply(
        owner, control.slot, control.op, signature,
        std::size_t(signature.n + signature.max_shift) * signature.k, values);
  }

private:
  tcgen05_operand_collectors<tcgen05_ws_signature, 4> banks_;
};
// A is stored before negation, scale multiplication or sparse expansion.
// N, source address and transpose are deliberately not part of its identity:
// source layouts are normalized to physical datapaths before filling the bank.
struct tcgen05_a_signature {
  unsigned m, k, group, format, origin;
  bool folded, sparse, integer, compact;
  bool operator==(const tcgen05_a_signature &b) const {
    return m == b.m && k == b.k && group == b.group && format == b.format &&
           origin == b.origin && folded == b.folded && sparse == b.sparse &&
           integer == b.integer && compact == b.compact;
  }
};
using tcgen05_a_collectors = tcgen05_operand_collectors<tcgen05_a_signature, 1>;
} // namespace flash_gpgpu_sim
