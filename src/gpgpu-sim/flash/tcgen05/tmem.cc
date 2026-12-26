#include "tmem.h"

#include <cassert>

namespace flash_gpgpu_sim {

namespace {

constexpr uint32_t kTcgen05TmemColumnMask = 0xffff;
constexpr uint32_t kTcgen05TmemColumnCount = kTcgen05TmemColumnMask + 1;
constexpr uint32_t kTcgen05TmemMinAllocColumns = 32;
constexpr uint32_t kTcgen05TmemMaxAllocColumns = 512;
constexpr uint32_t kTcgen05TmemLaneMask = 0xffff;
constexpr unsigned kTcgen05TmemLaneShift = 16;

bool is_power_of_two(uint32_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

} // namespace

tcgen05_tmem_address_t tcgen05_decode_tmem_address(uint32_t address) {
  return tcgen05_tmem_address_t{address >> kTcgen05TmemLaneShift,
                                address & kTcgen05TmemColumnMask};
}

uint32_t tcgen05_encode_tmem_address(uint32_t lane, uint32_t column) {
  assert(lane <= kTcgen05TmemLaneMask &&
         "TCGen05 TMEM lane index exceeds 16-bit address field");
  assert(column <= kTcgen05TmemColumnMask &&
         "TCGen05 TMEM column index exceeds 16-bit address field");
  return (lane << kTcgen05TmemLaneShift) | column;
}

uint32_t tcgen05_tmem_manager_t::alloc(const tcgen05_tmem_scope_t &scope,
                                       uint32_t ncols) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  scope_state_t &state = get_or_create_scope(scope);
  assert(!state.permit_relinquished &&
         "TCGen05 TMEM alloc after relinquish_alloc_permit is illegal");
  assert(ncols >= kTcgen05TmemMinAllocColumns &&
         ncols <= kTcgen05TmemMaxAllocColumns &&
         "TCGen05 TMEM allocation ncols must be in [32, 512]");
  assert(is_power_of_two(ncols) &&
         "TCGen05 TMEM allocation ncols must be a power of two");
  assert((state.last_allocation_ncols == 0 ||
          ncols <= state.last_allocation_ncols) &&
         "TCGen05 TMEM allocation ncols must not increase within a CTA");
  assert(state.next_base <= kTcgen05TmemColumnCount - ncols &&
         "TCGen05 TMEM allocation address overflow");

  uint32_t base = state.next_base;
  state.next_base += ncols;
  state.last_allocation_ncols = ncols;
  auto inserted = state.allocations.emplace(base, allocation_t{base, ncols});
  assert(inserted.second && "TCGen05 TMEM allocation base already exists");
  return base;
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

  // Functional simulation can replay warp-specialized code out of the real
  // hardware order. Keep retired ranges addressable until CTA teardown so
  // late-replayed TCGen05 ops do not fail after a producer warp deallocates.
  state->retired_allocations[base_column] = it->second;
  state->allocations.erase(it);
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

bool tcgen05_tmem_manager_t::has_allocation(const tcgen05_tmem_scope_t &scope,
                                            uint32_t base) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  const scope_state_t *state = find_scope(scope);
  uint32_t base_column = tcgen05_decode_tmem_address(base).column;
  return state &&
         state->allocations.find(base_column) != state->allocations.end();
}

bool tcgen05_tmem_manager_t::contains_range(const tcgen05_tmem_scope_t &scope,
                                            uint32_t address,
                                            uint32_t nwords) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  const scope_state_t *state = find_scope(scope);
  return state &&
         find_allocation_containing(*state, address, nwords) != nullptr;
}

unsigned tcgen05_tmem_manager_t::allocation_count(
    const tcgen05_tmem_scope_t &scope) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  const scope_state_t *state = find_scope(scope);
  return state ? state->allocations.size() : 0;
}

void tcgen05_tmem_manager_t::write_words(const tcgen05_tmem_scope_t &scope,
                                         uint32_t address,
                                         const std::vector<uint32_t> &values) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(!values.empty() && "TCGen05 TMEM write must be non-empty");
  scope_state_t &state = get_or_create_scope(scope);
  assert(find_accessible_allocation_containing(state, address, values.size()) !=
             nullptr &&
         "TCGen05 TMEM write outside allocation");

  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(address);
  for (uint32_t i = 0; i < values.size(); ++i) {
    state.words[tcgen05_encode_tmem_address(decoded.lane, decoded.column + i)] =
        values[i];
  }
}

std::vector<uint32_t>
tcgen05_tmem_manager_t::read_words(const tcgen05_tmem_scope_t &scope,
                                   uint32_t address, uint32_t nwords) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(nwords > 0 && "TCGen05 TMEM read must be non-empty");
  const scope_state_t *state = find_scope(scope);
  assert(state && "TCGen05 TMEM read from unknown scope");
  assert(find_accessible_allocation_containing(*state, address, nwords) !=
             nullptr &&
         "TCGen05 TMEM read outside allocation");

  std::vector<uint32_t> result(nwords, 0);
  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(address);
  for (uint32_t i = 0; i < nwords; ++i) {
    auto it = state->words.find(
        tcgen05_encode_tmem_address(decoded.lane, decoded.column + i));
    if (it != state->words.end())
      result[i] = it->second;
  }
  return result;
}

void tcgen05_tmem_manager_t::write_matrix_words(
    const tcgen05_tmem_scope_t &scope, uint32_t address,
    const std::vector<uint32_t> &values, uint32_t rows, uint32_t columns) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(rows > 0 && columns > 0 &&
         "TCGen05 TMEM matrix write must be non-empty");
  assert(values.size() == static_cast<size_t>(rows) * columns &&
         "TCGen05 TMEM matrix write size does not match shape");
  scope_state_t &state = get_or_create_scope(scope);
  assert(find_accessible_allocation_containing(state, address, columns) !=
             nullptr &&
         "TCGen05 TMEM matrix write outside allocation");

  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(address);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t column = 0; column < columns; ++column) {
      state.words[tcgen05_encode_tmem_address(decoded.lane + row,
                                              decoded.column + column)] =
          values[row * columns + column];
    }
  }
}

std::vector<uint32_t>
tcgen05_tmem_manager_t::read_matrix_words(const tcgen05_tmem_scope_t &scope,
                                          uint32_t address, uint32_t rows,
                                          uint32_t columns) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(rows > 0 && columns > 0 &&
         "TCGen05 TMEM matrix read must be non-empty");
  const scope_state_t *state = find_scope(scope);
  assert(state && "TCGen05 TMEM matrix read from unknown scope");
  assert(find_accessible_allocation_containing(*state, address, columns) !=
             nullptr &&
         "TCGen05 TMEM matrix read outside allocation");

  std::vector<uint32_t> result(rows * columns, 0);
  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(address);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t column = 0; column < columns; ++column) {
      auto it = state->words.find(tcgen05_encode_tmem_address(
          decoded.lane + row, decoded.column + column));
      if (it != state->words.end())
        result[row * columns + column] = it->second;
    }
  }
  return result;
}

std::vector<uint16_t> tcgen05_tmem_manager_t::read_matrix_packed_u16(
    const tcgen05_tmem_scope_t &scope, uint32_t address, uint32_t rows,
    uint32_t columns) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(rows > 0 && columns > 0 &&
         "TCGen05 TMEM packed-u16 matrix read must be non-empty");

  uint32_t word_columns = (columns + 1) / 2;
  const scope_state_t *state = find_scope(scope);
  assert(state && "TCGen05 TMEM matrix read from unknown scope");
  assert(find_accessible_allocation_containing(*state, address, word_columns) !=
             nullptr &&
         "TCGen05 TMEM matrix read outside allocation");

  std::vector<uint32_t> words(rows * word_columns, 0);
  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(address);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t column = 0; column < word_columns; ++column) {
      auto it = state->words.find(tcgen05_encode_tmem_address(
          decoded.lane + row, decoded.column + column));
      if (it != state->words.end())
        words[row * word_columns + column] = it->second;
    }
  }

  std::vector<uint16_t> result(rows * columns, 0);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t column = 0; column < columns; ++column) {
      uint32_t word = words[row * word_columns + column / 2];
      result[row * columns + column] = static_cast<uint16_t>(
          (column & 0x1) ? (word >> 16) : (word & 0xffff));
    }
  }
  return result;
}

void tcgen05_tmem_manager_t::write_cells(const tcgen05_tmem_scope_t &scope,
                                         const std::vector<uint32_t> &addresses,
                                         const std::vector<uint32_t> &values) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(addresses.size() == values.size());
  scope_state_t &state = get_or_create_scope(scope);
  for (size_t i = 0; i < addresses.size(); ++i) {
    assert(find_accessible_allocation_containing(state, addresses[i], 1) !=
               nullptr &&
           "TCGen05 TMEM cell write outside allocation");
    state.words[addresses[i]] = values[i];
  }
}

std::vector<uint32_t> tcgen05_tmem_manager_t::read_cells(
    const tcgen05_tmem_scope_t &scope,
    const std::vector<uint32_t> &addresses) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  const scope_state_t *state = find_scope(scope);
  assert(state && "TCGen05 TMEM cell read from unknown scope");
  std::vector<uint32_t> result(addresses.size(), 0);
  for (size_t i = 0; i < addresses.size(); ++i) {
    assert(find_accessible_allocation_containing(*state, addresses[i], 1) !=
               nullptr &&
           "TCGen05 TMEM cell read outside allocation");
    auto it = state->words.find(addresses[i]);
    if (it != state->words.end())
      result[i] = it->second;
  }
  return result;
}

void tcgen05_tmem_manager_t::shift_down(const tcgen05_tmem_scope_t &scope,
                                        uint32_t address) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  scope_state_t &state = get_or_create_scope(scope);
  assert(find_accessible_allocation_containing(state, address, 8) != nullptr &&
         "TCGen05 TMEM shift outside allocation");
  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(address);
  assert(decoded.lane % 32 == 0 &&
         "TCGen05 shift taddr lane must be aligned to 32");
  for (uint32_t lane = 31; lane > 0; --lane) {
    for (uint32_t column = 0; column < 8; ++column) {
      uint32_t src = tcgen05_encode_tmem_address(decoded.lane + lane - 1,
                                                 decoded.column + column);
      uint32_t dst = tcgen05_encode_tmem_address(decoded.lane + lane,
                                                 decoded.column + column);
      auto it = state.words.find(src);
      state.words[dst] = it == state.words.end() ? 0 : it->second;
    }
  }
  for (uint32_t column = 0; column < 8; ++column)
    state.words[tcgen05_encode_tmem_address(decoded.lane,
                                            decoded.column + column)] = 0;
}

std::vector<uint8_t> tcgen05_tmem_manager_t::read_scale_matrix(
    const tcgen05_tmem_scope_t &scope, uint32_t address, uint32_t rows,
    uint32_t scale_vec, uint32_t scale_factor_id) const {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  assert(rows > 0 && "TCGen05 TMEM scale read must be non-empty");
  assert(scale_vec == 1 || scale_vec == 2 || scale_vec == 4);
  assert(scale_factor_id + scale_vec <= 4 &&
         "TCGen05 scale-factor ID is out of range for scale_vec");

  const uint32_t columns = (rows + 31) / 32;
  const scope_state_t *state = find_scope(scope);
  assert(state && "TCGen05 TMEM scale read from unknown scope");
  const uint32_t base_address = address & 0x00ffffffu;
  assert(find_accessible_allocation_containing(*state, base_address,
                                               columns) != nullptr &&
         "TCGen05 TMEM scale read outside allocation");

  tcgen05_tmem_address_t decoded = tcgen05_decode_tmem_address(base_address);
  std::vector<uint8_t> result(rows * scale_vec, 0);
  for (uint32_t row = 0; row < rows; ++row) {
    const uint32_t lane = decoded.lane + (row % 32);
    const uint32_t column = decoded.column + (row / 32);
    uint32_t word = 0;
    auto it = state->words.find(tcgen05_encode_tmem_address(lane, column));
    if (it != state->words.end())
      word = it->second;
    for (uint32_t i = 0; i < scale_vec; ++i) {
      result[row * scale_vec + i] = static_cast<uint8_t>(
          (word >> (8 * (scale_factor_id + i))) & 0xff);
    }
  }
  return result;
}


void tcgen05_tmem_manager_t::clear_cta(unsigned sm_id, unsigned cta_id) {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  for (auto it = m_scopes.begin(); it != m_scopes.end();) {
    if (it->first.sm_id == sm_id && it->first.cta_id == cta_id) {
      it = m_scopes.erase(it);
    } else {
      ++it;
    }
  }
}

void tcgen05_tmem_manager_t::reset() {
  std::lock_guard<tcgen05_tmem_spinlock_t> lock(m_mutex);
  m_scopes.clear();
}

tcgen05_tmem_manager_t::scope_state_t &
tcgen05_tmem_manager_t::get_or_create_scope(const tcgen05_tmem_scope_t &scope) {
  return m_scopes[scope];
}

const tcgen05_tmem_manager_t::scope_state_t *
tcgen05_tmem_manager_t::find_scope(const tcgen05_tmem_scope_t &scope) const {
  auto it = m_scopes.find(scope);
  return it == m_scopes.end() ? nullptr : &it->second;
}

const tcgen05_tmem_manager_t::allocation_t *
tcgen05_tmem_manager_t::find_allocation_containing(const scope_state_t &state,
                                                   uint32_t address,
                                                   uint32_t nwords) const {
  if (nwords == 0)
    return nullptr;
  uint64_t begin = tcgen05_decode_tmem_address(address).column;
  uint64_t end = begin + nwords;
  if (end > kTcgen05TmemColumnCount)
    return nullptr;

  for (const auto &entry : state.allocations) {
    const allocation_t &allocation = entry.second;
    uint64_t alloc_begin = allocation.base;
    uint64_t alloc_end = alloc_begin + allocation.ncols;
    if (begin >= alloc_begin && end <= alloc_end)
      return &allocation;
  }
  return nullptr;
}

const tcgen05_tmem_manager_t::allocation_t *
tcgen05_tmem_manager_t::find_accessible_allocation_containing(
    const scope_state_t &state, uint32_t address, uint32_t nwords) const {
  const allocation_t *allocation =
      find_allocation_containing(state, address, nwords);
  if (allocation)
    return allocation;

  if (nwords == 0)
    return nullptr;
  uint64_t begin = tcgen05_decode_tmem_address(address).column;
  uint64_t end = begin + nwords;
  if (end > kTcgen05TmemColumnCount)
    return nullptr;

  for (const auto &entry : state.retired_allocations) {
    const allocation_t &retired = entry.second;
    uint64_t alloc_begin = retired.base;
    uint64_t alloc_end = alloc_begin + retired.ncols;
    if (begin >= alloc_begin && end <= alloc_end)
      return &retired;
  }
  return nullptr;
}

} // namespace flash_gpgpu_sim
