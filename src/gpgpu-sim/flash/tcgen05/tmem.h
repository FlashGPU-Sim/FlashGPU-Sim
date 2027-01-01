#ifndef FLASH_GPGPU_SIM_TCGEN05_TMEM_H
#define FLASH_GPGPU_SIM_TCGEN05_TMEM_H

#include "collector.h"
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace flash_gpgpu_sim {

class tcgen05_tmem_spinlock_t {
public:
  tcgen05_tmem_spinlock_t() noexcept { m_locked.store(false); }

  void lock() noexcept {
    bool expected = false;
    while (!m_locked.compare_exchange_weak(
        expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
      expected = false;
    }
  }

  void unlock() noexcept { m_locked.store(false, std::memory_order_release); }

private:
  std::atomic<bool> m_locked;
};

struct tcgen05_tmem_address_t {
  uint32_t lane;
  uint32_t column;
};

tcgen05_tmem_address_t tcgen05_decode_tmem_address(uint32_t address);
uint32_t tcgen05_encode_tmem_address(uint32_t lane, uint32_t column);

// Register transfers select their warp's fixed quarter, even when all warps
// use the same allocated base. Row bits 5:6 cannot select another quarter.
inline uint32_t tcgen05_tmem_warp_base(uint32_t base, unsigned warp) {
  return (base & ~0x00600000u) | ((warp % 4) << 21);
}
uint32_t tcgen05_tmem_register_address(uint32_t base_address,
                                       uint32_t warp_lane, uint32_t shape_lanes,
                                       uint32_t shape_bits,
                                       uint32_t register_index,
                                       bool packed = false);

struct tcgen05_tmem_scope_t {
  unsigned sm_id;
  unsigned cta_id;
  unsigned cta_group = 1;

  bool operator<(const tcgen05_tmem_scope_t &other) const {
    if (sm_id != other.sm_id)
      return sm_id < other.sm_id;
    // Storage ownership is per CTA; capacity is shared by all CTAs on an SM.
    // LD/ST have no cta_group qualifier.
    return cta_id < other.cta_id;
  }
};

class tcgen05_tmem_manager_t {
public:
  struct allocation_t {
    uint32_t base;
    uint32_t ncols;
  };

  void init_native_backing(const tcgen05_tmem_scope_t &scope, uint32_t ncols);
  uint32_t alloc(const tcgen05_tmem_scope_t &scope, uint32_t ncols,
                 const tcgen05_tmem_scope_t *peer = nullptr);
  bool prepare_alloc(const tcgen05_tmem_scope_t &scope, uint32_t ncols,
                     const tcgen05_tmem_scope_t *peer);
  bool prepare_dealloc(const tcgen05_tmem_scope_t &scope, uint32_t base,
                       uint32_t ncols, const tcgen05_tmem_scope_t &peer);
  bool can_alloc(const tcgen05_tmem_scope_t &scope, uint32_t ncols,
                 const tcgen05_tmem_scope_t *peer = nullptr) const;
  // Native allocation is one instruction for both CTAs; PTX invokes alloc
  // collectively once per CTA and consumes the peer reservation on arrival.
  bool try_alloc_native(const tcgen05_tmem_scope_t &scope, uint32_t ncols,
                        uint32_t &base, const tcgen05_tmem_scope_t *peer);
  void free_native(const tcgen05_tmem_scope_t &scope, uint32_t keep_blocks);
  void dealloc(const tcgen05_tmem_scope_t &scope, uint32_t base,
               uint32_t ncols);
  void relinquish_alloc_permit(const tcgen05_tmem_scope_t &scope);

  bool permit_relinquished(const tcgen05_tmem_scope_t &scope) const;
  bool has_allocation(const tcgen05_tmem_scope_t &scope, uint32_t base) const;
  bool contains_range(const tcgen05_tmem_scope_t &scope, uint32_t address,
                      uint32_t nwords) const;
  unsigned allocation_count(const tcgen05_tmem_scope_t &scope) const;

  void write_words(const tcgen05_tmem_scope_t &scope, uint32_t address,
                   const std::vector<uint32_t> &values);
  std::vector<uint32_t> read_words(const tcgen05_tmem_scope_t &scope,
                                   uint32_t address, uint32_t nwords) const;
  void write_matrix_words(const tcgen05_tmem_scope_t &scope, uint32_t address,
                          const std::vector<uint32_t> &values, uint32_t rows,
                          uint32_t columns);
  std::vector<uint32_t> read_matrix_words(const tcgen05_tmem_scope_t &scope,
                                          uint32_t address, uint32_t rows,
                                          uint32_t columns) const;
  std::vector<uint16_t>
  read_matrix_packed_u16(const tcgen05_tmem_scope_t &scope, uint32_t address,
                         uint32_t rows, uint32_t columns) const;

  std::vector<uint8_t> read_mxf4_scale_matrix(const tcgen05_tmem_scope_t &scope,
                                              uint32_t address,
                                              uint32_t logical_rows,
                                              uint32_t scales_per_row,
                                              uint8_t scale_factor_id) const;

  // Logical accumulator layout shared by PTX and SASS adapters. Layout B
  // folds CTA2 M128 across the upper datapaths; layout F spaces M64 rows.
  std::vector<uint32_t> read_accumulator(const tcgen05_tmem_scope_t &scope,
                                         uint32_t base, unsigned rows,
                                         unsigned columns, bool folded) const;
  void write_accumulator(const tcgen05_tmem_scope_t &scope, uint32_t base,
                         const std::vector<uint32_t> &values, unsigned rows,
                         unsigned columns, bool folded,
                         const uint32_t *disable_lanes = nullptr);

  template <typename T>
  bool ws_b(const tcgen05_tmem_scope_t &scope, unsigned owner,
            tcgen05_ws_collector_control control,
            tcgen05_ws_signature signature, std::vector<T> &values) {
    std::lock_guard<tcgen05_tmem_spinlock_t> guard(m_mutex);
    return get_or_create_scope(scope).ws_collectors.apply(owner, control,
                                                          signature, values);
  }

  template <typename T>
  bool a_collector(const tcgen05_tmem_scope_t &scope, unsigned owner,
                   tcgen05_collector_op op, tcgen05_a_signature signature,
                   std::vector<T> &values) {
    std::lock_guard<tcgen05_tmem_spinlock_t> guard(m_mutex);
    return get_or_create_scope(scope).a_collectors.apply(
        owner, 0, op, signature,
        std::size_t(signature.group) * 128 * signature.k, values);
  }

  // Move eight words from row i+1 to row i in each of four 32-row regions.
  // Each region's last row is retained, matching B200 measurements.
  bool shift_down(const tcgen05_tmem_scope_t &scope, uint32_t address);

  void clear_cta(unsigned sm_id, unsigned cta_id);
  void reset();

private:
  struct scope_state_t {
    tcgen05_ws_collectors ws_collectors;
    tcgen05_a_collectors a_collectors;
    uint32_t last_allocation_ncols = 0;
    bool permit_relinquished = false;
    // prepare_alloc reserves capacity before alloc consumes the receipt.
    // This phase applies to both single-CTA and paired allocations.
    bool allocation_receipt_pending = false;
    allocation_t pair_receipt{};
    uint32_t requested_pair_columns = 0;
    bool requested_pair_free = false;
    bool pending_pair_free = false;
    allocation_t free_receipt{};
    std::map<uint32_t, allocation_t> allocations;
    std::map<uint32_t, uint32_t> words;
  };

  scope_state_t &get_or_create_scope(const tcgen05_tmem_scope_t &scope);
  const scope_state_t *find_scope(const tcgen05_tmem_scope_t &scope) const;
  const allocation_t *find_allocation_containing(const scope_state_t &state,
                                                 uint32_t address,
                                                 uint32_t nwords) const;

  uint32_t free_base(const tcgen05_tmem_scope_t &scope, uint32_t ncols,
                     const tcgen05_tmem_scope_t *peer) const;
  void reserve(scope_state_t &state, const tcgen05_tmem_scope_t &scope,
               uint32_t base, uint32_t ncols);
  void release(scope_state_t &state, const tcgen05_tmem_scope_t &scope,
               uint32_t base, uint32_t ncols);
  std::map<unsigned, uint32_t> m_physical_used;
  std::map<tcgen05_tmem_scope_t, scope_state_t> m_scopes;
  mutable tcgen05_tmem_spinlock_t m_mutex;
};

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_TMEM_H
