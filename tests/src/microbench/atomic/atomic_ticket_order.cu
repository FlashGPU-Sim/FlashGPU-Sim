// Simulator determinism probe: cold-process runs must agree across host threads.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

__global__ void atomic_ticket_order(unsigned *counter, unsigned *tickets,
                                    unsigned *checksums) {
  if (threadIdx.x != 0) return;
  // Absolute simulated time aligns otherwise staggered CTA dispatches. This
  // is a simulator stress fixture, not a native latency calibration.
  while (clock64() < 20000ull) {
    asm volatile("" ::: "memory");
  }
  const unsigned ticket = atomicAdd(counter, 1u);
  unsigned value = ticket;
  for (unsigned i = 0; i < 16u * (ticket % 7u + 1u); ++i) {
    asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(value));
  }
  tickets[blockIdx.x] = ticket;
  checksums[blockIdx.x] = value;
}

int main() {
  constexpr unsigned blocks = 64;
  unsigned *counter = nullptr, *tickets = nullptr, *checksums = nullptr;
  check(cudaMalloc(&counter, sizeof(unsigned)));
  check(cudaMalloc(&tickets, blocks * sizeof(unsigned)));
  check(cudaMalloc(&checksums, blocks * sizeof(unsigned)));
  check(cudaMemset(counter, 0, sizeof(unsigned)));
  atomic_ticket_order<<<blocks, 32>>>(counter, tickets, checksums);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  std::vector<unsigned> returned(blocks), results(blocks);
  unsigned count = 0;
  check(cudaMemcpy(&count, counter, sizeof(unsigned), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(returned.data(), tickets, blocks * sizeof(unsigned),
                   cudaMemcpyDeviceToHost));
  check(cudaMemcpy(results.data(), checksums, blocks * sizeof(unsigned),
                   cudaMemcpyDeviceToHost));
  std::vector<bool> seen(blocks, false);
  bool valid = count == blocks;
  for (unsigned i = 0; i < blocks; ++i) {
    const unsigned ticket = returned[i];
    if (ticket >= blocks || seen[ticket]) {
      valid = false;
      continue;
    }
    seen[ticket] = true;
    unsigned expected = ticket;
    for (unsigned j = 0; j < 16u * (ticket % 7u + 1u); ++j)
      expected = expected * 1664525u + 1013904223u;
    valid &= results[i] == expected;
    std::printf("TICKET cta=%u value=%u checksum=%u\n", i, ticket, results[i]);
  }
  check(cudaFree(checksums));
  check(cudaFree(tickets));
  check(cudaFree(counter));
  std::printf("TICKET_VALID=%u\n", unsigned(valid));
  return valid ? 0 : 1;
}
