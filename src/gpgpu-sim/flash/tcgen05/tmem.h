#ifndef FLASH_GPGPU_SIM_TCGEN05_TMEM_H
#define FLASH_GPGPU_SIM_TCGEN05_TMEM_H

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

struct tcgen05_tmem_scope_t {
  unsigned sm_id;
  unsigned cta_id;
  unsigned cta_group;

  bool operator<(const tcgen05_tmem_scope_t &other) const {
    if (sm_id != other.sm_id)
      return sm_id < other.sm_id;
    if (cta_id != other.cta_id)
      return cta_id < other.cta_id;
    return cta_group < other.cta_group;
  }
};

class tcgen05_tmem_manager_t {
public:
  struct allocation_t {
    uint32_t base;
    uint32_t ncols;
  };

  uint32_t alloc(const tcgen05_tmem_scope_t &scope, uint32_t ncols);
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
  // Read block scale factors in the PTX scale-factor TMEM layout
  // (32-lane form): logical row r lives at lane (r % 32) in
  // subpartition group g = r / 32.  Scale factor i sits at byte
  // position p = scale_factor_id + i of the row's byte stream:
  // column base_column + g + group_stride * (p / 4), byte p % 4 of
  // that word, where group_stride is 4 for rows <= 128 and 8 for
  // rows > 128.  For scale_vec <= 4 with ID + scale_vec <= 4 this
  // is the single-word layout; the K=96 .block32 (3X) and .block16
  // (6X) forms spill into the next column group exactly as the PTX
  // scale-layout figures show.  Returns rows x scale_vec raw bytes,
  // row-major.  The address lane field is masked off, matching the
  // scale operand encoding where the upper bits may carry the
  // scale-factor ID convenience value.
  std::vector<uint8_t> read_scale_matrix(const tcgen05_tmem_scope_t &scope,
                                         uint32_t address, uint32_t rows,
                                         uint32_t scale_vec,
                                         uint32_t scale_factor_id) const;

  void clear_cta(unsigned sm_id, unsigned cta_id);
  void reset();

private:
  struct scope_state_t {
    uint32_t next_base = 0;
    uint32_t last_allocation_ncols = 0;
    bool permit_relinquished = false;
    std::map<uint32_t, allocation_t> allocations;
    std::map<uint32_t, allocation_t> retired_allocations;
    std::map<uint32_t, uint32_t> words;
  };

  scope_state_t &get_or_create_scope(const tcgen05_tmem_scope_t &scope);
  const scope_state_t *find_scope(const tcgen05_tmem_scope_t &scope) const;
  const allocation_t *find_allocation_containing(const scope_state_t &state,
                                                 uint32_t address,
                                                 uint32_t nwords) const;
  const allocation_t *find_accessible_allocation_containing(
      const scope_state_t &state, uint32_t address, uint32_t nwords) const;

  std::map<tcgen05_tmem_scope_t, scope_state_t> m_scopes;
  mutable tcgen05_tmem_spinlock_t m_mutex;
};

} // namespace flash_gpgpu_sim

#endif // FLASH_GPGPU_SIM_TCGEN05_TMEM_H
