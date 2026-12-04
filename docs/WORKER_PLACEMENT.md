# Verified worker CPU placement

`WorkerPool::new_with_placement(config, policy)` optionally binds each newly
created worker to one allowed logical CPU. The existing `WorkerPool::new` API
uses `WorkerPlacement::Inherit`: it preserves inherited affinity and the existing
1..=64-worker configuration, including intentional oversubscription. PoolConfig
has no new required fields.

The implementation uses the safe current-thread APIs in pinned `rustix 0.38.44`.
The hardware and runtime crates continue to deny unsafe code; no local unsafe
block or raw thread identifier is added. The upstream syscall implementation is
a dependency, not independently audited code in this slice. Linux is supported;
explicit binding on other platforms returns an unsupported-platform error.
Inherited pools remain usable there with unavailable observations represented
as None.

## Policies and plans

Import policies from `rci_runtime::placement::WorkerPlacement`:

| Policy | Assignment |
|---|---|
| Inherit | Preserve each thread's inherited mask; observation is best effort. |
| Compact | Increasing allowed logical CPU IDs, one distinct CPU per worker. |
| Explicit(ids) | Exactly one distinct, caller-allowed CPU per worker in the supplied order. |
| SpreadNuma | Round-robin across sorted NUMA-node CPU lists intersected with caller affinity. |
| NumaNode(id) | Increasing allowed CPU IDs within the named NUMA CPU node. |

Compact describes CPU-ID ordering, not inferred physical-core/cache proximity.
NUMA policies select **CPUs**, not memory allocation nodes. Memory-only nodes
may have empty CPU lists. Missing CPU topology, ambiguous spread membership,
unknown nodes and insufficient eligible CPUs produce errors rather than silently
falling back. Spread requires every allowed CPU to have one known node. Explicit
policies reject duplicate IDs or a list whose length differs from worker count.

`policy.plan(workers)` resolves a plan without changing affinity. Its
`allowed_cpu_ids` come from the calling thread's kernel affinity mask, not the
host online CPU count, available_parallelism, a CPU quota or a NUMA memory mask.
Binding never expands that mask. IDs outside rustix's fixed CpuSet range fail;
an OS mask too large for that representation also fails instead of truncating.
Hotplug/cpuset changes can invalidate a previously resolved plan.

## Startup and observations

The pool waits for each worker's startup acknowledgement. A bound worker checks
its inherited allowed mask, sets its own singleton affinity, reads it back and
requires an exact match before accepting tasks. `worker_bindings()` returns
worker index, requested CPU, observed mask and startup executing-CPU snapshots.
`placement_plan()` returns the caller mask and ordered assignments. These are
startup observations, not continuous enforcement against external OS changes.

Spawn, binding, verification or startup-panic failure closes the queue and joins
all workers already started. No partial pool escapes. A failed bound worker
terminates; it cannot later execute unbound work. The caller's own mask remains
unchanged. `PoolError::Placement` preserves the structured placement/OS error;
this new enum variant extends the provisional pre-1.0 public API.

The hardware module `rci_hardware::affinity` also exposes safe current-thread
mask/CPU observations and single-CPU binding. Direct binding intentionally
changes only its caller. A read-back failure after setting can leave affinity
changed; pool startup handles that by terminating the failed new worker. There
is no restoring guard or promise that direct API failure restores a prior mask.

## Correctness and portability evidence

Ten new tests cover sparse/ordered masks, invalid worker/list/CPU requests,
constrained NUMA intersections, memory-only nodes, incomplete/ambiguous topology,
actual affinity read-back and executing-CPU observations, caller isolation,
startup failure/panic cleanup and correct graph execution on NUMA-selected CPUs.
Synthetic two-node fixtures test ordering; they do not prove multi-node memory
placement. Native Linux integration tests exercise actual allowed CPUs and the
available host topology. Existing worker/decoder/cancellation tests still apply.

Local validation passed 304 workspace tests/doctests, both optional pinned FP32
and quantized checkpoint regressions, strict all-target Clippy, formatting,
warning-free docs and AArch64 all-target cross-compilation. The preceding worker
hosting commit `5463889` passed native x86-64 and ARM64 CI (run `47303710161`).
Native placement qualification for this new code is collected by the workflow,
which runs the tests and uploads inspect-placement reports on both architectures.

```sh
cargo run --release -p rci-bench --example inspect-placement --locked > placement.json
cargo run --release -p rci-bench --example concurrent-model --locked -- /path/model.gguf --placement > model-placement.json
cargo test -p rci-hardware -p rci-runtime --locked
```

## Model experiment scope

The optional --placement matrix retains the direct serial and inherited 1/2/4
worker cases, then adds Compact 1/2/4 workers with recorded startup bindings.
It requires at least four allowed CPUs and fails explicitly if that condition
is unmet. Eight independent shared-weight sequences prefill the same 64-token
prompt with private contiguous KV. All full logits match direct execution
exactly. Three warmups precede 20 measured rounds (160 request samples per mode).
Loading, resets, pool creation, binding and validation are outside timing.
Round wall time includes request scheduling/result receive; request latency ends
at checked-step completion. P50/p95/p99 use nearest rank. See DECODER_POOL.md for
the distinction between direct call latency and queue-inclusive pool latency.

Modes run sequentially on the reported four-core AMD EPYC Linux shared host,
without fixed frequency, thermal/background-load controls or randomized pairing.
Inherited and Compact modes form a within-build comparison of CPU-affinity
policies, not proof of a universal affinity speedup. Earlier unbound reports
remain retained separately with their exact sources. This is a tiny-checkpoint
experiment, not a production tail-latency guarantee or a full CPU matrix.

| Storage | Workers | Affinity | Round p50 ms | Prompt tokens/s | Request p99 ms |
|---|---:|---|---:|---:|---:|
| FP32 | 1 | inherit | 30.823 | 16,507 | 31.153 |
| FP32 | 2 | inherit | 15.843 | 32,255 | 16.166 |
| FP32 | 4 | inherit | 7.951 | 62,901 | 8.747 |
| FP32 | 1 | compact | 30.850 | 16,480 | 31.753 |
| FP32 | 2 | compact | 15.644 | 32,701 | 15.947 |
| FP32 | 4 | compact | 8.052 | 57,458 | 15.373 |
| Q4_0 | 1 | inherit | 133.364 | 3,817 | 136.948 |
| Q4_0 | 2 | inherit | 66.877 | 7,635 | 68.754 |
| Q4_0 | 4 | inherit | 34.343 | 14,921 | 34.941 |
| Q4_0 | 1 | compact | 132.957 | 3,837 | 135.719 |
| Q4_0 | 2 | compact | 66.838 | 7,640 | 67.761 |
| Q4_0 | 4 | compact | 33.930 | 15,040 | 34.867 |
| Q8_0 | 1 | inherit | 133.299 | 3,838 | 134.128 |
| Q8_0 | 2 | inherit | 66.700 | 7,659 | 68.056 |
| Q8_0 | 4 | inherit | 34.263 | 14,733 | 38.204 |
| Q8_0 | 1 | compact | 132.481 | 3,861 | 133.940 |
| Q8_0 | 2 | compact | 66.821 | 7,646 | 67.750 |
| Q8_0 | 4 | compact | 34.209 | 14,904 | 35.330 |

On this run, four-worker FP32 Compact throughput was about 8.7% lower than
inherited affinity, and its request p99 was 15.373 ms versus 8.747 ms. Q4/Q8
throughputs were close. These observations do not isolate a cause under the
sequential shared-host protocol; no universal speedup is claimed, and inherited
affinity remains the default. The unfavorable samples are retained.

Raw samples and build/model/hardware hashes:

- [Local startup masks and NUMA CPU selection](qualification/worker-placement-x86_64.json)
- [FP32 model comparison](qualification/stories260k-worker-placement.json)
- [Q4_0 model comparison](qualification/stories260k-q4-worker-placement.json)
- [Q8_0 model comparison](qualification/stories260k-q8-worker-placement.json)

## Remaining memory-placement scope

CPU affinity does not bind/migrate existing weight or KV allocations. Those
buffers are constructed on the caller before submission; worker-local temporary
allocation follows the kernel/allocator's existing memory policy. The shared
FIFO can assign successive sequence steps to different workers. No NUMA-aware
sequence residency, global deduplicated admission or memory-locality guarantee
follows from these CPU assignments. Explicit NUMA memory policy, page-location
verification and multi-node hardware experiments remain open. The local host
has one observed NUMA node, so no multi-node qualification is claimed.

CPU placement commit `9a691fe` passed both native jobs in run `47308400373`.
Matching [x86-64](qualification/worker-placement-x86_64-ci.json) and
[ARM64](qualification/worker-placement-aarch64-ci.json) reports verify inherited,
Compact, SpreadNuma and NumaNode(0) startup observations without changing caller
masks. All explicit worker masks and executing-CPU snapshots match requests.
Separate optional task memory policy and first-touch evidence are now documented
in [NUMA_MEMORY.md](NUMA_MEMORY.md); CPU policies retain their CPU-only scope.
