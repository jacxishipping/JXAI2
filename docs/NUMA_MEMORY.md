# Optional NUMA memory policy and first-touch evidence

CPU affinity and NUMA memory policy are separate controls. The new
`rci_memory::numa` API applies a current-thread memory policy and can query the
locations of newly faulted anonymous pages. Worker startup can apply the same
policy independently of its CPU-affinity policy.

The Linux task policy governs subsequent page allocations; it does not move
pages that are already resident. Cpuset restrictions still constrain usable
memory nodes. Existing weight/KV buffers and recycled allocator pages therefore
cannot be claimed as relocated by this API. This scope follows the kernel's
NUMA memory-policy model. See the primary Linux memory-policy documentation and
system-call contracts listed below.

## API and policies

`NumaPolicy` supports:

| Policy | Behavior |
|---|---|
| Inherit | Do not set policy; record best-effort allowed-node/current-policy observations. |
| Default | Remove an explicit task policy and verify the default-policy read-back. |
| Bind(nodes) | Request allocation restricted to the selected memory-node set. |
| Preferred(node) | Request one preferred node, permitting the kernel's fallback behavior. |
| Interleave(nodes) | Request interleaving across a selected node set; no exact page-count ratio is promised. |

Node lists must be nonempty where required, distinct and below the explicit
4,096-node mask bound. Validation happens before syscalls and node-list copies.
Allowed memory nodes are queried separately from allowed CPUs. Explicit policies
reject requested nodes outside that memory mask, set no optional relative/static
flags, and require exact mode/nodemask read-back. Unknown inherited modes/flags
remain visible as raw kernel values rather than being guessed.

`WorkerPool::new_with_options(config, WorkerOptions { placement, memory_policy })`
configures both controls. Existing constructors retain inherited memory policy.
Each new worker completes CPU initialization, applies/verifies its memory policy,
then acknowledges readiness. Any explicit-policy error closes startup and joins
all workers already started. `worker_memory_policies()` exposes one observation
per worker in index order. `PlacementError::MemoryPolicy` retains structured
validation, OS or verification failure. New options, observation APIs and error
variants extend the provisional pre-1.0 API.

```rust
use rci_memory::numa::allowed_nodes;
use rci_runtime::{PoolConfig, WorkerPool};
use rci_runtime::placement::{NumaPolicy, WorkerOptions, WorkerPlacement};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let node = *allowed_nodes()?.first().ok_or("no allowed memory nodes")?;
    let pool = WorkerPool::new_with_options(
        PoolConfig { workers: 2, queue_capacity: 8, max_payload_bytes: 512 << 20 },
        WorkerOptions {
            placement: WorkerPlacement::Inherit,
            memory_policy: NumaPolicy::Bind(vec![node]),
        },
    )?;
    assert_eq!(pool.worker_memory_policies().len(), 2);
    Ok(())
}
```

Direct `apply_current_thread()` changes its caller. A failure after a successful
set can leave policy changed; no restoring guard is implied. Use an isolated
thread if that matters, as pool startup does. Child threads created afterward
inherit the policy; existing sibling threads are not changed. No PID-targeted
operation, page migration or mbind of caller storage is exposed.

## Bounded page-location probe

`probe_current_thread(pages, max_bytes)` creates a fresh private anonymous map,
writes once at each base-page offset, queries the actual node for every sampled
address, then unmaps before returning copied metadata. It admits 1..=256 pages,
checks multiplication, the explicit byte limit and a 16 MiB cap, and checks query
availability before mapping. Page size comes from the OS through rustix. No file
mapping, external lifetime contract or raw pointer is exposed.

The returned report records page size, mapped bytes, node IDs, current policy
and allowed memory nodes. A successful Bind probe verifies every sampled page
belongs to its requested set. Preferred/interleaved allocation may fall back;
the report retains actual locations without asserting exact distribution. These
are point-in-time samples, not a residency guarantee against later migration.
Probe limits bound the request, not physical-memory availability under pressure.
Startup model allocations and caller-retained buffers have separate accounting.

## Validation and native evidence

Ten new tests cover nodemask word/highest-bit boundaries, malformed/duplicate/
forbidden node sets, rejection without changing current policy, inherited query
failures, probe bounds, isolated policy read-back, first-touch samples, optional
worker observations and explicit-policy startup. Existing partial-startup cleanup
tests now inject a memory-policy failure as well. Capability-aware tests permit
only recognized permission/unimplemented OS rejections; unexpected ABI/argument
or verification failures still fail the tests. A pool unit test runs the probe
inside an actual hosted worker with verified Bind policy when available.

Local validation passed 314 workspace tests/doctests plus both optional pinned
FP32/quantized checkpoint regressions, strict all-target Clippy, formatting,
warning-free documentation and AArch64 all-target cross-compilation. The local
[NUMA memory report](qualification/numa-memory-x86_64.json) records allowed node
0, successful two-worker policy startup, exact read-back for all five modes,
and 16 freshly written base-page samples per mode on node 0. The parent policy
was observed unchanged. This is actual single-node first-touch evidence, not a
synthetic multi-node result. Build/source/hardware metadata and every sampled
node remain in the raw JSON.

```sh
cargo run --release -p rci-bench --example inspect-numa --locked > numa-memory.json
cargo test -p rci-memory --lib numa --locked
cargo test -p rci-runtime --test numa_policy --locked
```

The inspect-numa example runs up to eight candidate nodes, retains expected
permission/unavailable results explicitly and exits nonzero for unexpected
failures. CI runs it on native x86-64 and ARM64 and retains its JSON even on
failure. A reported rejection is not positive placement qualification. The
preceding CPU-affinity commit `9a691fe` passed both native jobs in run
`47308400373`; matching startup reports are linked from WORKER_PLACEMENT.md.

## Unsafe boundary author review

Only the private Linux backend in rci-memory allows the four new unsafe blocks.
The runtime/hardware crates continue to deny unsafe code. The review checked:

- Linux syscall numbers and mode constants come from pinned libc 0.2.191;
  query flags match linux/mempolicy.h. Variadic scalars use machine-word widths.
- Get-policy masks are initialized, unsigned-long aligned, exactly 4,096 bits
  and word-multiple sized. Exclusive C-int/mask outputs stay live through each
  synchronous call; no foreign pointer escapes or aliases an active Rust borrow.
- Set-policy masks contain only validated in-range IDs and remain immutable
  through the call. Default uses a null mask and zero length.
- Address queries use offsets strictly inside a live, initialized anonymous
  MmapMut. Every page was write-faulted first. NODE|ADDR queries location, not
  contents; its C-int result has exclusive storage. The map is dropped only
  after all queries return. No manual Send/Sync implementation is introduced.
- Negative returns preserve the OS error before outputs are interpreted.
  Invalid requests fail before policy changes; explicit read-back mismatch
  fails startup. Inherit records observation errors and performs no set call.

This is an author review, not an independent unsafe audit or sanitizer proof.
Kernel-ABI contracts and upstream libc/memmap2/rustix implementations remain
trusted boundaries. Broader M8 stress, fuzzing and independent review remain.

## Remaining scope

The host has one observed NUMA node. Multi-node page placement, inter-node
bandwidth/latency and production inference locality are not qualified. Existing
model/allocator pages are not relocated; page-specific binding, NUMA-resident
weight/KV construction and sequence-to-worker residency remain open. Shared
weight/slab accounting now exists within explicit cross-pool admission domains;
see [decoder hosting](DECODER_POOL.md). It does not establish memory locality.
Broader model/hardware qualification remains separate. No throughput improvement is inferred from these correctness probes.

Primary contracts: [Linux kernel NUMA memory policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html),
[set_mempolicy](https://man7.org/linux/man-pages/man2/set_mempolicy.2.html) and
[get_mempolicy](https://man7.org/linux/man-pages/man2/get_mempolicy.2.html).

## Native x86-64 and ARM64 policy qualification

Commit `a1be0a2` passed both native CI jobs in run `47310740261`.
Each architecture verified two-worker startup/read-back for all five policy
cases, 16 freshly written page locations per case, and unchanged parent policy.
Every observed page was on the job's single allowed node 0. These runs therefore
exercise real syscalls on both ABIs, with no permission/unavailable bypass, while
still leaving multi-node behavior unqualified. Matching lscpu snapshots identify
the actual job CPU models:

| Architecture | Reported CPU | Policies with verified probes | Sampled page locations | Allowed nodes |
|---|---|---:|---:|---|
| x86_64 | Intel(R) Xeon(R) 6975P-C | 5 | 80 | [0] |
| aarch64 | Neoverse-V3 | 5 | 80 | [0] |

Raw paired evidence: [x86-64 policy/pages](qualification/numa-memory-x86_64-ci.json),
[x86-64 CPU](qualification/numa-memory-x86_64-cpu.json),
[ARM64 policy/pages](qualification/numa-memory-aarch64-ci.json) and
[ARM64 CPU](qualification/numa-memory-aarch64-cpu.json). Each report's source hash
matches the committed implementation exactly. Neither CPU assignment nor this
fresh-page experiment demonstrates relocation of existing model buffers.
