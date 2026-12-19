# Cluster Launch Control

`clusterlaunchcontrol.try_cancel` / `query_cancel` support for persistent
kernels that cancel not-yet-started CTA clusters and take over their work
(SM100 and later PTX).

## Supported forms

```ptx
clusterlaunchcontrol.try_cancel.async[.shared::cta].mbarrier::complete_tx::bytes[.multicast::cluster::all].b128
  [response], [mbarrier];

clusterlaunchcontrol.query_cancel.is_canceled.pred.b128
  pred, response_handle;

clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128
  {x, y, z, ignored}, response_handle;

clusterlaunchcontrol.query_cancel.get_first_ctaid::{x,y,z}.b32.b128
  coord, response_handle;
```

The response handle is a scalar `.b128` register. `ld.shared.b128`,
`st.shared.b128`, and `mov.b128` pack/unpack between a `.b128` register
and `{b64, b64}` / `{b32, b32, b32, b32}` vectors are supported, as
compiler-generated code materializes handles that way.

## Semantics

- `try_cancel` atomically claims the next not-yet-issued CTA cluster of
  the running grid (a single CTA for ordinary launches) under a mutex, so
  concurrent requests from resident CTAs never claim the same cluster.
  Claimed CTAs are skipped by the issue cursor and never run; the
  requesting CTA is responsible for their work. When no cluster remains
  to cancel, the request fails, which is the persistent-kernel exit
  signal.
- The 16-byte opaque response is written to the response address and 16
  transaction bytes are completed on the mbarrier. A completion that
  precedes the matching `mbarrier.arrive.expect_tx` is retained by the
  mbarrier model, so the libcu++ issue-then-expect ordering works.
- The multicast form writes the same response at the same shared-memory
  offsets in every CTA of the requesting cluster and completes each
  CTA's own mbarrier. For an ordinary (non-cluster) launch it delivers
  locally.
- Response and mbarrier addresses must name `shared::cta` memory of the
  requesting CTA (shared offset, generic shared pointer, or compact
  mapa encoding of the requesting CTA), 16-byte and 8-byte aligned
  respectively. Peer addresses and misaligned addresses are rejected
  with a diagnostic.
- `query_cancel.is_canceled` decodes the response;
  `get_first_ctaid` returns the first CTA id of the canceled cluster
  (the fourth `v4` component is zero). Querying coordinates of a failed
  response is undefined in PTX; the model returns zeros.

## Model limits

- Only not-yet-issued CTA clusters can be canceled. CTAs that have
  issued but not yet executed are not canceled; they run their own work,
  and unissued work is either canceled/taken over or issued later, so
  grid coverage is preserved either way. A partially issued cluster is
  never canceled: requests fail until the issue cursor reaches the next
  cluster boundary.
- Completion is modeled at issue: the response write and mbarrier
  completion happen in the functional handler, with mbarrier-class issue
  timing and no separate Cluster Launch Control latency model. Programs
  may only rely on the mbarrier phase for ordering, which is preserved.
- Multicast delivery completes a peer mbarrier only if that mbarrier is
  already initialized, matching the existing peer TMA completion model;
  conforming programs initialize all cluster mbarriers and cluster-sync
  before the leader issues the request.
- PTX frontend only; SASS Cluster Launch Control is not implemented.
- The shipped `SM100_B200` configuration is 148 clusters of 1 SM, so
  cluster launches larger than one CTA cannot run there. Multi-CTA
  multicast delivery uses the same cluster peer walk as TMA multicast
  and is covered by the single-CTA multicast form plus unit tests of
  the cluster claim logic on that configuration.

## Validation

```bash
./tests/run_tests.py run --arch sm100 --group blackwell \
  --gtest-filter 'ClusterLaunchControl*'
./tests/run_tests.py run --arch sm100 --group unit \
  --gtest-filter 'KernelInfoFrontend*'
```

The test runs a persistent work-stealing kernel over 512
tiles with one resident CTA per SM and checks every tile is processed
exactly once with at least one successful cancellation, plus the
generic-address and multicast forms on the failure path.
