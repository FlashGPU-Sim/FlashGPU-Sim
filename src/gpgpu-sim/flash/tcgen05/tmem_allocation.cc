#include "tmem.h"
#include <cassert>
namespace flash_gpgpu_sim {
namespace {
constexpr uint32_t kTcgen05TmemMinAllocColumns = 32;
constexpr uint32_t kTcgen05TmemMaxAllocColumns = 512;
bool is_power_of_two(uint32_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}
} // namespace
void tcgen05_tmem_manager_t::init_native_backing(
    const tcgen05_tmem_scope_t &scope, uint32_t ncols) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  auto &state = get_or_create_scope(scope);
  assert(state.allocations.empty() && state.words.empty());
  assert(ncols == 512);
  state.allocations.emplace(0, allocation_t{0, ncols});
}

uint32_t
tcgen05_tmem_manager_t::free_base(const tcgen05_tmem_scope_t &scope,
                                  uint32_t ncols,
                                  const tcgen05_tmem_scope_t *peer) const {
  assert(ncols >= 32 && ncols <= 512 && "ncols must be in [32, 512]");
  assert(is_power_of_two(ncols) && "ncols must be a power of two");
  auto used = [&](unsigned sm) {
    auto it = m_physical_used.find(sm);
    return it == m_physical_used.end() ? 0u : it->second;
  };
  assert((!peer || peer->sm_id != scope.sm_id) &&
         "Paired TMEM requires two distinct SMs");
  const auto occupied = used(scope.sm_id) | (peer ? used(peer->sm_id) : 0);
  const auto blocks = ncols / 32, mask = (1u << blocks) - 1;
  for (unsigned base = 0; base + blocks <= 16; base += blocks)
    if (!(occupied & (mask << base)))
      return base * 32;
  return 512;
}

void tcgen05_tmem_manager_t::reserve(scope_state_t &state,
                                     const tcgen05_tmem_scope_t &scope,
                                     uint32_t base, uint32_t ncols) {
  assert(!state.permit_relinquished &&
         "TCGen05 TMEM alloc after relinquish_alloc_permit is illegal");
  assert(
      (!state.last_allocation_ncols || ncols <= state.last_allocation_ncols) &&
      "TCGen05 TMEM allocation ncols must not increase within a CTA");
  const uint32_t mask = ((1u << (ncols / 32)) - 1) << (base / 32);
  assert(!(m_physical_used[scope.sm_id] & mask));
  m_physical_used[scope.sm_id] |= mask;
  state.last_allocation_ncols = ncols;
  const bool inserted =
      state.allocations.emplace(base, allocation_t{base, ncols}).second;
  assert(inserted);
}

bool tcgen05_tmem_manager_t::can_alloc(const tcgen05_tmem_scope_t &scope,
                                       uint32_t ncols,
                                       const tcgen05_tmem_scope_t *peer) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  const auto *state = find_scope(scope);
  if (peer && state && state->allocation_receipt_pending) {
    assert(state->pair_receipt.ncols == ncols);
    return true;
  }
  return free_base(scope, ncols, peer) != 512;
}

bool tcgen05_tmem_manager_t::prepare_alloc(const tcgen05_tmem_scope_t &scope,
                                           uint32_t ncols,
                                           const tcgen05_tmem_scope_t *peer) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  auto &state = get_or_create_scope(scope);
  if (state.allocation_receipt_pending) {
    assert(state.pair_receipt.ncols == ncols);
    return true;
  }
  if (peer) {
    state.requested_pair_columns = ncols;
    auto &other = get_or_create_scope(*peer);
    if (other.allocation_receipt_pending || !other.requested_pair_columns)
      return false;
    assert(other.requested_pair_columns == ncols &&
           "Mismatched paired allocation sizes");
  }
  const auto base = free_base(scope, ncols, peer);
  if (base == 512)
    return false;
  // Reserve while holding the same lock as the capacity test. A peer SM may
  // issue concurrently; a check-then-allocate sequence would race with it.
  reserve(state, scope, base, ncols);
  state.allocation_receipt_pending = true;
  state.pair_receipt = {base, ncols};
  state.requested_pair_columns = 0;
  if (peer) {
    auto &other = get_or_create_scope(*peer);
    reserve(other, *peer, base, ncols);
    other.allocation_receipt_pending = true;
    other.pair_receipt = {base, ncols};
    other.requested_pair_columns = 0;
  }
  return true;
}

bool tcgen05_tmem_manager_t::prepare_dealloc(const tcgen05_tmem_scope_t &scope,
                                             uint32_t base, uint32_t ncols,
                                             const tcgen05_tmem_scope_t &peer) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  auto &state = get_or_create_scope(scope);
  if (state.pending_pair_free) {
    assert(state.free_receipt.base == base &&
           state.free_receipt.ncols == ncols);
    return true;
  }
  state.requested_pair_free = true;
  state.free_receipt = {base, ncols};
  auto &other = get_or_create_scope(peer);
  if (other.pending_pair_free || !other.requested_pair_free)
    return false;
  assert(other.free_receipt.base == base && other.free_receipt.ncols == ncols &&
         "Mismatched paired deallocation");
  state.pending_pair_free = other.pending_pair_free = true;
  state.requested_pair_free = other.requested_pair_free = false;
  return true;
}

uint32_t tcgen05_tmem_manager_t::alloc(const tcgen05_tmem_scope_t &scope,
                                       uint32_t ncols,
                                       const tcgen05_tmem_scope_t *peer) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  auto &state = get_or_create_scope(scope);
  if (state.allocation_receipt_pending) {
    assert(state.pair_receipt.ncols == ncols);
    state.allocation_receipt_pending = false;
    return state.pair_receipt.base;
  }
  const auto base = free_base(scope, ncols, peer);
  assert(base != 512 && "TMEM allocation requires capacity admission");
  reserve(state, scope, base, ncols);
  if (peer) {
    auto &other = get_or_create_scope(*peer);
    assert(!other.allocation_receipt_pending && "Unconsumed paired allocation");
    reserve(other, *peer, base, ncols);
    other.allocation_receipt_pending = true;
    other.pair_receipt = {base, ncols};
  }
  return base;
}

bool tcgen05_tmem_manager_t::try_alloc_native(
    const tcgen05_tmem_scope_t &scope, uint32_t ncols, uint32_t &base,
    const tcgen05_tmem_scope_t *peer) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  base = free_base(scope, ncols, peer);
  if (base == 512)
    return false;
  reserve(get_or_create_scope(scope), scope, base, ncols);
  if (peer)
    reserve(get_or_create_scope(*peer), *peer, base, ncols);
  return true;
}

void tcgen05_tmem_manager_t::release(scope_state_t &state,
                                     const tcgen05_tmem_scope_t &scope,
                                     uint32_t base, uint32_t ncols) {
  m_physical_used[scope.sm_id] &= ~(((1u << (ncols / 32)) - 1) << (base / 32));
  state.allocations.erase(base);
  for (auto word = state.words.begin(); word != state.words.end();) {
    const auto column = tcgen05_decode_tmem_address(word->first).column;
    if (column >= base && column < base + ncols)
      word = state.words.erase(word);
    else
      ++word;
  }
}

void tcgen05_tmem_manager_t::free_native(const tcgen05_tmem_scope_t &scope,
                                         uint32_t keep_blocks) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  auto &state = get_or_create_scope(scope);
  std::vector<allocation_t> released;
  for (const auto &entry : state.allocations) {
    const auto &a = entry.second;
    const auto mask = ((1u << (a.ncols / 32)) - 1) << (a.base / 32);
    assert((!(keep_blocks & mask) || (keep_blocks & mask) == mask) &&
           "Native TMEM free must release complete allocations");
    if (!(keep_blocks & mask))
      released.push_back(a);
  }
  for (const auto &a : released)
    release(state, scope, a.base, a.ncols);
}

void tcgen05_tmem_manager_t::dealloc(const tcgen05_tmem_scope_t &scope,
                                     uint32_t base, uint32_t ncols) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  scope_state_t *state = &get_or_create_scope(scope);
  assert(ncols >= kTcgen05TmemMinAllocColumns &&
         ncols <= kTcgen05TmemMaxAllocColumns &&
         "TCGen05 TMEM deallocation ncols must be in [32, 512]");
  assert(is_power_of_two(ncols) &&
         "TCGen05 TMEM deallocation ncols must be a power of two");
  uint32_t base_column = tcgen05_decode_tmem_address(base).column;
  auto it = state->allocations.find(base_column);
  assert(it != state->allocations.end() &&
         "TCGen05 TMEM dealloc of unknown base");
  assert(it->second.ncols == ncols &&
         "TCGen05 TMEM dealloc size does not match allocation");

  state->pending_pair_free = false;
  release(*state, scope, base_column, ncols);
}

void tcgen05_tmem_manager_t::relinquish_alloc_permit(
    const tcgen05_tmem_scope_t &scope) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  get_or_create_scope(scope).permit_relinquished = true;
}

bool tcgen05_tmem_manager_t::permit_relinquished(
    const tcgen05_tmem_scope_t &scope) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  const scope_state_t *state = find_scope(scope);
  return state && state->permit_relinquished;
}

void tcgen05_tmem_manager_t::clear_cta(unsigned sm_id, unsigned cta_id) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  for (auto it = m_scopes.begin(); it != m_scopes.end();) {
    if (it->first.sm_id == sm_id && it->first.cta_id == cta_id) {
      for (const auto &entry : it->second.allocations) {
        const auto &a = entry.second;
        m_physical_used[sm_id] &=
            ~(((1u << (a.ncols / 32)) - 1) << (a.base / 32));
      }
      it = m_scopes.erase(it);
    } else {
      ++it;
    }
  }
}

void tcgen05_tmem_manager_t::reset() {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  m_scopes.clear();
  m_physical_used.clear();
}

} // namespace flash_gpgpu_sim
