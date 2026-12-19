// Virtual-memory / multicast backing store for FlashGPU-Sim.
//
// The functional global memory (memory_space_impl) is a sparse hash of
// blocks keyed by device virtual address.  CUDA virtual memory management
// (cuMemCreate/cuMemMap/...), multicast objects and external memory need
// the opposite view: a physical allocation that can be aliased at several
// virtual addresses, unmapped and remapped, broadcast to several bound
// allocations, or backed by an imported file descriptor.  This module owns
// that state.  memory_space_impl consults it for every global access that
// overlaps a reservation; addresses outside every reservation keep the
// original sparse-block fast path untouched.
#ifndef vm_memory_h_INCLUDED
#define vm_memory_h_INCLUDED

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace flash_vm {

// Access protection bits, values match CUmemAccess_flags.
enum Access : int {
  kAccessNone = 0,
  kAccessRead = 1,
  kAccessReadWrite = 3,
};

// A physical allocation's bytes.  Owned either by an in-process buffer
// (cuMemCreate), an mmap of an imported fd (external memory / shareable
// handle import), or a caller-owned host buffer.
struct Backing {
  uint8_t *data = nullptr;
  size_t size = 0;
  // Keeps `data` alive: a std::vector<uint8_t>, an mmap deleter, ...
  std::shared_ptr<void> owner;
  mutable std::mutex mutex;
};

std::shared_ptr<Backing> make_backing(size_t size);
std::shared_ptr<Backing> make_mmap_backing(int fd, size_t size, bool writable,
                                           bool *ok);

// One device allocation bound into a multicast object at mc_offset.
struct MulticastBinding {
  size_t mc_offset = 0;
  size_t size = 0;
  int device = 0;
  std::shared_ptr<Backing> backing;
  size_t backing_offset = 0;
};

struct MulticastState {
  size_t size = 0;           // bytes bindable per device
  unsigned num_devices = 0;  // team size from CUmulticastObjectProp
  std::vector<int> devices;  // devices added via cuMulticastAddDevice
  std::vector<MulticastBinding> bindings;
  mutable std::mutex mutex;
};

// --- reservations and mappings -------------------------------------------
// Reserve [va, va+size).  va==0 picks the next free range from the VM
// arena.  Returns the base, or 0 on overlap/invalid size.
uint64_t reserve(uint64_t va, size_t size, size_t alignment);
// Free a reservation (and any mappings inside it).  False if unknown.
bool release_reservation(uint64_t va, size_t size);
bool is_reserved(uint64_t va, size_t size);

// Map a backing (or multicast object) into a reserved range.  The range
// must be reserved and currently unmapped.  New mappings start with
// kAccessNone, matching cuMemMap semantics, unless access says otherwise.
bool map_backing(uint64_t va, size_t size, std::shared_ptr<Backing> backing,
                 size_t backing_offset, int access);
bool map_multicast(uint64_t va, size_t size,
                   std::shared_ptr<MulticastState> mc, size_t mc_offset,
                   int access);
// Unmap exactly [va, va+size); it must match one mapping.  The range
// becomes a plain reservation again.
bool unmap(uint64_t va, size_t size);
// Set access on a mapped range (may span several adjacent mappings).
bool set_access(uint64_t va, size_t size, int access);
// Current access for the mapping containing va, or -1 if unmapped.
int get_access(uint64_t va);
// Backing+offset mapped at va (for cuMemRetainAllocationHandle), or
// nullptr.  For multicast mappings returns nullptr and sets *mc.
std::shared_ptr<Backing> backing_at(uint64_t va, size_t *offset,
                                    std::shared_ptr<MulticastState> *mc);

// --- data path ------------------------------------------------------------
// True when [va, va+size) overlaps any reservation (mapped or not), i.e.
// the sparse-block path must not be used for it.
bool overlaps_reservation(uint64_t va, size_t size);
// Validate that [va, va+size) is fully mapped with at least `need` access
// for the parts inside reservations.  Parts outside reservations are
// ordinary device memory and always pass.  Returns 0 ok, 1 unmapped,
// 2 access denied.
int check_access(uint64_t va, size_t size, bool write);

// Segmented read/write: bytes inside mappings go to/from the backing
// (broadcast to every multicast binding on write, first binding on read);
// bytes outside reservations are delegated to `fallback`.  Returns false
// (and transfers nothing for the faulting segment) on unmapped/access
// faults inside a reservation.  Callers that must not fault (host copies)
// validate with check_access first.
struct Fallback {
  virtual ~Fallback() = default;
  virtual void read(uint64_t va, size_t size, void *dst) = 0;
  virtual void write(uint64_t va, size_t size, const void *src) = 0;
};
bool read(uint64_t va, size_t size, void *dst, Fallback *fallback);
bool write(uint64_t va, size_t size, const void *src, Fallback *fallback);

// --- multimem -------------------------------------------------------------
// Resolve the multicast bindings covering [va, va+size) when va is inside
// a multicast mapping.  Each entry is (backing, offset) for the byte at
// va.  Empty when va is not a multicast mapping.
struct Target {
  std::shared_ptr<Backing> backing;
  size_t offset = 0;
};
std::vector<Target> multicast_targets(uint64_t va, size_t size);
bool is_multicast(uint64_t va);

}  // namespace flash_vm

#endif
