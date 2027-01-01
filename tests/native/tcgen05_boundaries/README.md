# TCGen05 boundary qualification

`tests/src/tcgen05/tmem_shift_commit_test.cu` is the common numerical launch
fixture for PTX, SASS, and native SM100. It checks single/paired SHIFT, nonzero
issuer lanes, row/column guards, and remote commit with encoded/generic addresses
in both directions in two independent clusters. The 2026-12-26 B200 run found
that DOWN reads row i+1 into i across all four independent 32-row regions;
aligned row bits do not select just one quarter. Raw matrices additionally
confirm each region's last row is retained. The fixture can save every output
word under `TCGEN05_RAW_DIR` for independent comparison, including rows excluded
from the ISA-level assertion. The corrected eight-case suite passes natively and
under NCU full/base-clock profiling.

`allocation_pressure.cu` records allocation/free timestamps and returned TMEM
addresses for 128/256/512 columns at 1x/4x SM-count CTAs, with three rounds. All
holders release independently; no global spin barrier can deadlock admission.
Compare overlap only within each SM. The acquired timestamp includes a CTA
barrier, so it is not the instruction's intrinsic latency. This probe is intended
to distinguish allocation contention/reuse from CTA admission, not fit a new
latency parameter. An external timeout bounds the whole process.

The native package contains a separately linked real-CUDA test binary, the
allocation probe, sources, disassembly, SHA-256 manifest, and `collect.sh`.
Collection runs correctness first, then NCU `--set full --clock-control base`
without changing application clocks. Results must be copied and hashed locally
before deleting any remote files. The script does not shut down the host.

`tests/src/tcgen05/tmem_fence_handoff_test.cu` tests CP -> MMA handoff
between lanes 0 and 7 of the same warp, with one/eight CP operations before
handoff. It uses fence-before, warp synchronization and fence-after without
an intervening CP commit/wait; the consumer's MMA still has commit/wait before
ordinary TMEM loads. This follows the ISA's same-warp pipelined case and does
not assert that cross-warp handoff needs no explicit completion.

These fixtures do not calibrate SHIFT's isolated service interval or implement
the physical-capacity allocator. Functional success is reported separately from
those pending timing/resource models.
