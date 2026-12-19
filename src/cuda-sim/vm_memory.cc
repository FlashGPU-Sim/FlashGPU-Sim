#include "vm_memory.h"

#include <algorithm>
#include <cstring>
#include <map>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define FLASH_VM_HAVE_MMAP 1
#endif

namespace flash_vm {
namespace {

// VM arena: far above GLOBAL_HEAP_START (0xC00000000) so reservations can
// never collide with the bump-allocator heap, static globals, or the
// generic shared/local windows.
constexpr uint64_t kArenaBase = 0x200000000000ULL;  // 32 TiB
constexpr uint64_t kArenaEnd = 0x400000000000ULL;   // 64 TiB

struct Mapping {
  uint64_t va = 0;
  size_t size = 0;
  int access = kAccessNone;
  std::shared_ptr<Backing> backing;      // plain mapping
  size_t backing_offset = 0;
  std::shared_ptr<MulticastState> mc;    // multicast mapping
  size_t mc_offset = 0;
};

struct State {
  std::mutex mutex;
  std::map<uint64_t, size_t> reservations;  // base -> size
  std::map<uint64_t, Mapping> mappings;     // base -> mapping
  uint64_t next_va = kArenaBase;
};

State &state() {
  static State s;
  return s;
}

bool overlaps(uint64_t a, size_t as, uint64_t b, size_t bs) {
  return a < b + bs && b < a + as;
}

// Caller holds state().mutex.
const Mapping *mapping_at(uint64_t va) {
  auto &m = state().mappings;
  auto it = m.upper_bound(va);
  if (it == m.begin()) return nullptr;
  --it;
  if (va < it->second.va + it->second.size) return &it->second;
  return nullptr;
}

bool reserved_locked(uint64_t va, size_t size) {
  for (auto &kv : state().reservations)
    if (kv.first <= va && va + size <= kv.first + kv.second) return true;
  return false;
}

// Resolve one segment [va, va+size) that lies inside a single mapping to
// its target(s).  Plain: one target.  Multicast: every binding covering
// the segment (bindings are granularity sized, segments never straddle a
// binding boundary because callers split at mapping edges and bindings
// are checked to fully cover).
std::vector<Target> targets_locked(const Mapping &m, uint64_t va, size_t size,
                                   bool *covered) {
  std::vector<Target> out;
  *covered = true;
  size_t delta = (size_t)(va - m.va);
  if (!m.mc) {
    out.push_back({m.backing, m.backing_offset + delta});
    return out;
  }
  size_t mc_pos = m.mc_offset + delta;
  std::lock_guard<std::mutex> lock(m.mc->mutex);
  for (auto &b : m.mc->bindings) {
    if (b.mc_offset <= mc_pos && mc_pos + size <= b.mc_offset + b.size)
      out.push_back({b.backing, b.backing_offset + (mc_pos - b.mc_offset)});
  }
  if (out.empty()) *covered = false;
  return out;
}

bool transfer(uint64_t va, size_t size, void *buf, bool is_write,
              Fallback *fallback) {
  size_t done = 0;
  while (done < size) {
    uint64_t cur = va + done;
    size_t remain = size - done;
    std::vector<Target> targets;
    size_t segment = 0;
    bool in_reservation = false;
    {
      std::lock_guard<std::mutex> lock(state().mutex);
      for (auto &kv : state().reservations) {
        if (overlaps(cur, remain, kv.first, kv.second)) {
          in_reservation = true;
          break;
        }
      }
      if (!in_reservation) {
        // Whole remainder may still hit a later reservation; cap the
        // fallback segment at the next reservation base.
        segment = remain;
        for (auto &kv : state().reservations) {
          if (kv.first > cur)
            segment = std::min(segment, (size_t)(kv.first - cur));
        }
      } else {
        const Mapping *m = mapping_at(cur);
        if (!m) return false;  // reserved but unmapped: fault
        if (is_write && m->access != kAccessReadWrite) return false;
        if (!is_write && m->access == kAccessNone) return false;
        segment = std::min(remain, (size_t)(m->va + m->size - cur));
        bool covered = false;
        targets = targets_locked(*m, cur, segment, &covered);
        if (!covered) return false;  // multicast range with no binding
      }
    }
    if (!in_reservation) {
      if (fallback) {
        if (is_write)
          fallback->write(cur, segment, (const uint8_t *)buf + done);
        else
          fallback->read(cur, segment, (uint8_t *)buf + done);
      } else if (!is_write) {
        std::memset((uint8_t *)buf + done, 0, segment);
      }
    } else if (is_write) {
      // Broadcast: every multicast target receives the bytes.
      for (auto &t : targets) {
        std::lock_guard<std::mutex> lock(t.backing->mutex);
        std::memcpy(t.backing->data + t.offset, (const uint8_t *)buf + done,
                    segment);
      }
    } else {
      auto &t = targets.front();
      std::lock_guard<std::mutex> lock(t.backing->mutex);
      std::memcpy((uint8_t *)buf + done, t.backing->data + t.offset, segment);
    }
    done += segment;
  }
  return true;
}

}  // namespace

std::shared_ptr<Backing> make_backing(size_t size) {
  auto b = std::make_shared<Backing>();
  auto buf = std::make_shared<std::vector<uint8_t>>(size, 0);
  b->data = buf->data();
  b->size = size;
  b->owner = buf;
  return b;
}

std::shared_ptr<Backing> make_mmap_backing(int fd, size_t size, bool writable,
                                           bool *ok) {
  *ok = false;
#ifdef FLASH_VM_HAVE_MMAP
  int prot = PROT_READ | (writable ? PROT_WRITE : 0);
  void *p = mmap(nullptr, size, prot, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) return nullptr;
  auto b = std::make_shared<Backing>();
  b->data = (uint8_t *)p;
  b->size = size;
  b->owner = std::shared_ptr<void>(p, [size](void *q) { munmap(q, size); });
  *ok = true;
  return b;
#else
  (void)fd;
  (void)size;
  (void)writable;
  return nullptr;
#endif
}

uint64_t reserve(uint64_t va, size_t size, size_t alignment) {
  if (size == 0) return 0;
  if (alignment == 0) alignment = 1;
  if (alignment & (alignment - 1)) return 0;
  std::lock_guard<std::mutex> lock(state().mutex);
  uint64_t base = va;
  if (base == 0) {
    base = (state().next_va + alignment - 1) & ~(uint64_t)(alignment - 1);
    // Skip over any explicit reservations in the way.
    bool moved = true;
    while (moved) {
      moved = false;
      for (auto &kv : state().reservations) {
        if (overlaps(base, size, kv.first, kv.second)) {
          base = (kv.first + kv.second + alignment - 1) &
                 ~(uint64_t)(alignment - 1);
          moved = true;
        }
      }
    }
    if (base + size > kArenaEnd) return 0;
    state().next_va = base + size;
  } else {
    if (base & (alignment - 1)) return 0;
    for (auto &kv : state().reservations)
      if (overlaps(base, size, kv.first, kv.second)) return 0;
  }
  state().reservations[base] = size;
  return base;
}

bool release_reservation(uint64_t va, size_t size) {
  std::lock_guard<std::mutex> lock(state().mutex);
  auto it = state().reservations.find(va);
  if (it == state().reservations.end() || it->second != size) return false;
  // Drop mappings inside; their backings survive via handle references.
  for (auto mit = state().mappings.begin(); mit != state().mappings.end();) {
    if (mit->first >= va && mit->first < va + size)
      mit = state().mappings.erase(mit);
    else
      ++mit;
  }
  state().reservations.erase(it);
  return true;
}

bool is_reserved(uint64_t va, size_t size) {
  std::lock_guard<std::mutex> lock(state().mutex);
  return reserved_locked(va, size);
}

namespace {
bool map_common(uint64_t va, size_t size, Mapping m) {
  if (size == 0) return false;
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!reserved_locked(va, size)) return false;
  for (auto &kv : state().mappings)
    if (overlaps(va, size, kv.first, kv.second.size)) return false;
  m.va = va;
  m.size = size;
  state().mappings[va] = std::move(m);
  return true;
}
}  // namespace

bool map_backing(uint64_t va, size_t size, std::shared_ptr<Backing> backing,
                 size_t backing_offset, int access) {
  if (!backing || backing_offset + size > backing->size) return false;
  Mapping m;
  m.access = access;
  m.backing = std::move(backing);
  m.backing_offset = backing_offset;
  return map_common(va, size, std::move(m));
}

bool map_multicast(uint64_t va, size_t size,
                   std::shared_ptr<MulticastState> mc, size_t mc_offset,
                   int access) {
  if (!mc || mc_offset + size > mc->size) return false;
  Mapping m;
  m.access = access;
  m.mc = std::move(mc);
  m.mc_offset = mc_offset;
  return map_common(va, size, std::move(m));
}

bool unmap(uint64_t va, size_t size) {
  std::lock_guard<std::mutex> lock(state().mutex);
  auto it = state().mappings.find(va);
  if (it == state().mappings.end() || it->second.size != size) return false;
  state().mappings.erase(it);
  return true;
}

bool set_access(uint64_t va, size_t size, int access) {
  std::lock_guard<std::mutex> lock(state().mutex);
  size_t done = 0;
  // Validate full coverage first so a partial failure changes nothing.
  while (done < size) {
    const Mapping *m = mapping_at(va + done);
    if (!m) return false;
    done += std::min(size - done, (size_t)(m->va + m->size - (va + done)));
  }
  done = 0;
  while (done < size) {
    auto it = state().mappings.upper_bound(va + done);
    --it;
    it->second.access = access;
    done += std::min(size - done, (size_t)(it->second.va + it->second.size -
                                           (va + done)));
  }
  return true;
}

int get_access(uint64_t va) {
  std::lock_guard<std::mutex> lock(state().mutex);
  const Mapping *m = mapping_at(va);
  return m ? m->access : -1;
}

std::shared_ptr<Backing> backing_at(uint64_t va, size_t *offset,
                                    std::shared_ptr<MulticastState> *mc) {
  std::lock_guard<std::mutex> lock(state().mutex);
  const Mapping *m = mapping_at(va);
  if (!m) return nullptr;
  if (mc) *mc = m->mc;
  if (offset) *offset = m->backing_offset + (size_t)(va - m->va);
  return m->backing;
}

bool overlaps_reservation(uint64_t va, size_t size) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (state().reservations.empty()) return false;
  for (auto &kv : state().reservations)
    if (overlaps(va, size, kv.first, kv.second)) return true;
  return false;
}

int check_access(uint64_t va, size_t size, bool write) {
  std::lock_guard<std::mutex> lock(state().mutex);
  size_t done = 0;
  while (done < size) {
    uint64_t cur = va + done;
    bool in_res = false;
    uint64_t res_end = 0;
    for (auto &kv : state().reservations) {
      if (cur >= kv.first && cur < kv.first + kv.second) {
        in_res = true;
        res_end = kv.first + kv.second;
        break;
      }
      if (kv.first > cur && kv.first < va + size) {
        // Ordinary memory up to the next reservation.
        done += (size_t)(kv.first - cur);
        in_res = false;
        res_end = kv.first;
        break;
      }
    }
    if (!in_res) {
      if (res_end == 0) break;  // rest is ordinary memory
      continue;
    }
    const Mapping *m = mapping_at(cur);
    if (!m) return 1;
    if (write && m->access != kAccessReadWrite) return 2;
    if (!write && m->access == kAccessNone) return 2;
    if (m->mc) {
      bool covered = false;
      size_t seg = std::min(size - done, (size_t)(m->va + m->size - cur));
      targets_locked(*m, cur, seg, &covered);
      if (!covered) return 1;
    }
    done += std::min(size - done, (size_t)(m->va + m->size - cur));
  }
  return 0;
}

bool read(uint64_t va, size_t size, void *dst, Fallback *fallback) {
  return transfer(va, size, dst, false, fallback);
}

bool write(uint64_t va, size_t size, const void *src, Fallback *fallback) {
  return transfer(va, size, const_cast<void *>(src), true, fallback);
}

std::vector<Target> multicast_targets(uint64_t va, size_t size) {
  std::lock_guard<std::mutex> lock(state().mutex);
  const Mapping *m = mapping_at(va);
  if (!m || !m->mc) return {};
  if (va + size > m->va + m->size) return {};
  bool covered = false;
  auto out = targets_locked(*m, va, size, &covered);
  return covered ? out : std::vector<Target>{};
}

bool is_multicast(uint64_t va) {
  std::lock_guard<std::mutex> lock(state().mutex);
  const Mapping *m = mapping_at(va);
  return m && m->mc != nullptr;
}

}  // namespace flash_vm
