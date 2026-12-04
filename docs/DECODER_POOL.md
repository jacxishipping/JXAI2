# Bounded incremental decoder hosting

`WorkerPool::try_submit_decoder(DecoderRequest)` runs one incremental token chunk
on the existing fixed worker threads and FIFO queue. A request owns its decoder,
token Vec and one-way cancellation token. Immutable weights can be shared with
Arc; cache/sequence state moves between caller and worker without cloning.
Independent requests execute concurrently; kernels inside each request remain
single-threaded. A decoder has exactly one owner and cannot run two simultaneous
steps. No sequence-ID lookup, hidden resident-session registry, implicit retry or
fused multi-sequence tensor operation is introduced.

## Ownership and errors

Create a request with `DecoderRequest::new(decoder, ids)` and submit it. Accepted
jobs return `DecoderJobHandle`; `wait()` returns `DecoderExecution`. Its `output()`
borrows either logits/reports or the model error, and `request()` borrows the
returned sequence state. `into_parts()` transfers `(DecoderRequest,
Result<DecodeOutput, DecoderError>)` back to the caller for continuation/retry.
Replace tokens and use a fresh cancellation token for a new cancellable step.

A synchronous failure returns `Box<DecoderRejection>` containing the pool error
and the **entire original request**, including retained Vec capacity and decoder
ownership. This includes queue-full, disconnected, pre-cancelled and payload
admission errors. No accepted step is started on a rejected request. The private
handoff mutex protects only an Option containing ownership; it is released before
model execution. It does not serialize inference across workers.

Accepted model errors (invalid tokens, empty/oversized chunks, cancellation,
budget/cache exhaustion) return in `DecoderExecution`, preserving prior decoder
state under the decoder's existing all-layer transaction. A worker panic becomes
`PoolError::WorkerPanicked` and discards the decoder; potentially inconsistent
state is not exposed. Allocation aborts/panic=abort cannot be recovered.

Dropping a job handle abandons observation and does not stop accepted work.
`cancel()` or a cloned cancellation token requests cooperative cancellation.
Cancelled queued work retains its reservation until dequeued; active work checks
at existing decoder checkpoints. A last-checkpoint race may return success.
Dropping the pool drains accepted work and joins threads, so it can block.
Results and weight owners may outlive the pool.

## Admission and observations

Graph and decoder requests use the same atomic aggregate payload budget.
Decoder submission reserves its private step allowance plus
`tokens.capacity() * 4`, and charges each actual shared weight owner and fixed
KV slab once across all accepted requests and held results in the domain.
Equal bytes in independently loaded owners do not deduplicate. Each standalone
decoder's own conservative limit still includes complete weights/slab.

For decoder limit `L`, shared weights `W`, optional shared slab `S`, and token
capacity bytes `T`, private admission is `L - W - S + T`. The aggregate charge is
the sum of private allowances plus the union of live shared allocations. A
contiguous cache stays private. A block slab includes its free capacity, never
only its currently occupied blocks. Graph reservations use the same atomic
counter and compete with these charges under one cap.

Existing pool constructors create an independent domain. To enforce one global
cap across several pools, clone a `PayloadAdmission` into each constructor:

```rust
use rci_runtime::{PayloadAdmission, PoolConfig, WorkerPool};
use rci_runtime::placement::WorkerOptions;
let limit = 512 * 1024 * 1024;
let domain = PayloadAdmission::new(limit);
let config = PoolConfig { workers: 2, queue_capacity: 8, max_payload_bytes: limit };
let a = WorkerPool::new_with_admission(config, WorkerOptions::default(), domain.clone())?;
let b = WorkerPool::new_with_admission(config, WorkerOptions::default(), a.admission())?;
Ok::<(), Box<dyn std::error::Error>>(())
```

Each pool keeps its own workers, queue and placement policy; both report the
same domain totals. A mismatched configured limit returns
`PoolError::AdmissionLimitMismatch` before worker creation. Retain the domain
handle to observe reservations after either pool drops. Independent domains
have independent caps and may charge the same owner separately.

When execution finishes, admission shrinks to retained decoder payload, owned
tokens and actual logits capacity (zero logits on model error). Holding a
`DecoderExecution` retains that reservation, even after the pool drops.
`into_parts()` releases it: state and outputs transferred to direct caller
ownership are outside pool admission and require caller-side accounting.
The pool is not an RSS or caller-lifetime memory limiter. Metadata, report
vectors, queue/Arc/Mutex overhead and kernel stack frames are excluded.

`reserved_payload_bytes()` observes the atomic domain total. `payload_stats()`
on the pool or domain returns total/private/shared bytes and the unique shared
allocation count. `DecoderExecution::retained_payload_bytes()` remains that
result's logical full payload (including its complete referenced weights/slab),
so summing results can exceed the union charged to the domain. Its
`private_payload_bytes()` and `shared_payload_bytes()` expose this split.
The shared ledger holds strong owner handles through unregistering, preventing
allocation-ID reuse while charged. Its lock covers accounting only, never model
execution or slab operations. Queue failures, admission failures, cancellation,
errors, abandoned handles and unwinding preserve cleanup/ownership guarantees.

`DecoderTiming` exposes
submission-entry-to-worker-step-start (`queue_wait`, including admission/handoff)
and checked-step `execution` durations. Their sum ends at step completion before
lease shrink and result transport. It excludes caller observation delay; timing
is diagnostic rather than a response-time guarantee.

## Validation

Additional shared-admission tests cover all weight/slab sharing combinations,
equal-content distinct allocations, exact and one-byte-short caps, transactional
queue rejection, concurrent graph/decoder accounting, checked overflow, panic
cleanup, independent domains, cross-pool caps and results outliving all pools.
`KvBlockPool::allocation_id()` is process-local allocation identity, valid while
an associated owner remains alive; it is neither persistent nor a content hash.

The trained-checkpoint admission qualifier checks FP32/Q4_0/Q8_0/BF16 with 1/2/4
sequences, 1/2 pools, contiguous/shared-slab KV, exact caps and one-byte-short
rejection (80 cases). It compares all logits exactly to direct execution and
verifies all reservations disappear after the last result drops. Native x86-64
and ARM64 checkpoint CI runs it and preserves the JSON with other artifacts.
The [local report](qualification/shared-admission-x86_64.json) pins source,
binary, catalogue, model and script hashes. Reproduce without network access:

```sh
cargo build --release -p rci-runtime --example shared-admission --locked
python3 scripts/qualify_shared_admission.py --files /path/files.json \
  --rust-example target/release/examples/shared-admission --output admission.json
```

In the recorded four-sequence/two-pool shared-slab cases, completed admitted
payload is the following union. The logical sum intentionally repeats each
result's shared owners; the difference is removed from aggregate admission:

| Storage | Union bytes | Logical sum bytes | Duplicate bytes avoided |
|---|---:|---:|---:|
| FP32 | 1,834,768 | 7,314,448 | 5,479,680 |
| Q4_0 + FP32 down | 1,019,888 | 4,054,928 | 3,035,040 |
| Q8_0 + FP32 down | 1,138,416 | 4,529,040 | 3,390,624 |
| BF16 | 1,250,576 | 4,977,680 | 3,727,104 |

These are reservation-accounting differences, not allocations reclaimed from
the process: all decoders already share their actual weights/slab in both counts.

Native CI run `47402482653` at `65a1b91` passed all four jobs, including all eight
trained-checkpoint regression harnesses and these 80 admission cases on **each**
native x86-64/ARM64 host. The [CI evidence index](qualification/shared-admission-native-ci.json)
pins the downloaded admission reports and CPU files; their source fingerprint
matches the local admission report. Historical timing reports below keep their
own original source attribution.

The following counts and timings describe the original hosting qualification;
they retain their original source hashes and do not remeasure the new accounting.

Three integration tests cover 1/2/4 workers, eight distinct sequences, private
contiguous/block caches, exact direct logits, continued steps, shared owner
identity, result lifetime, token-capacity admission, invalid tokens, context and
empty chunks, pre-cancelled retry and release on ownership transfer. Three
controlled unit tests cover queue-full ownership return, queued cancellation,
disconnection, abandoned handles and shared graph/decoder admission. Existing
all-layer cancellation/rollback and compressed decoder tests remain in force.
Local validation passed 294 workspace tests/doctests and both optional pinned
checkpoint regressions, strict all-target Clippy, AArch64 cross-compilation,
warning-free docs and formatting. Real-model reports below also exercise actual
hosted FP32/Q4_0/Q8_0 computations.

## Reproducible request scaling experiment

```sh
cargo run --release -p rci-bench --example concurrent-model --locked -- /path/model.gguf > concurrency.json
cargo test -p rci-runtime --test decoder_pool --locked
```

Eight independent sequences prefill the same explicit 64-token prompt with
private contiguous KV and shared immutable weights. Three warmup rounds precede
20 measured rounds per mode (160 request samples). Direct serial execution is
followed by pool modes with 1/2/4 workers. Loading, reset and correctness checks
are outside timing. Batch wall time includes all steps (and pool scheduling/
result receive). Per-request pooled latency ends at worker step completion;
direct latency covers each call without prior serial waiting and is not directly
comparable to queued latency. Percentiles use nearest rank, including round p50.
All full logits are checked exactly against direct serial execution.

The host is the reported four-core AMD EPYC Linux environment; no affinity,
frequency, background-load or NUMA controls are applied. These are short closed
batches on a tiny checkpoint, not an arrival-rate workload, saturation curve,
production p99 guarantee or full hardware matrix. They do establish measured
request-level scaling and queue-inclusive tail samples for this workload.

| Storage | Mode | Round p50 ms | Prompt tokens/s | Request p95 ms | Request p99 ms |
|---|---|---:|---:|---:|---:|
| FP32 | direct serial | 29.852 | 16,973 | — | — |
| FP32 | pool 1 | 30.016 | 16,844 | 30.045 | 32.823 |
| FP32 | pool 2 | 15.452 | 32,697 | 16.057 | 16.742 |
| FP32 | pool 4 | 7.925 | 62,487 | 8.396 | 10.366 |
| Q4_0 | direct serial | 132.881 | 3,840 | — | — |
| Q4_0 | pool 1 | 132.839 | 3,847 | 132.831 | 134.765 |
| Q4_0 | pool 2 | 66.832 | 7,619 | 67.336 | 68.865 |
| Q4_0 | pool 4 | 34.164 | 14,928 | 34.686 | 35.019 |
| Q8_0 | direct serial | 132.504 | 3,852 | — | — |
| Q8_0 | pool 1 | 132.723 | 3,857 | 132.862 | 133.498 |
| Q8_0 | pool 2 | 66.498 | 7,645 | 66.584 | 68.607 |
| Q8_0 | pool 4 | 34.438 | 14,743 | 34.519 | 36.441 |

Raw reports retain all round/request samples, model/source hashes, build flags,
hardware and environment:

- [FP32](qualification/stories260k-concurrent-prefill.json)
- [Q4_0 with FP32 down projections](qualification/stories260k-q4-concurrent-prefill.json)
- [Q8_0 with FP32 down projections](qualification/stories260k-q8-concurrent-prefill.json)

Broader models, longer steady-state decode, variable arrivals, fused batches,
shared-slab contention, worker affinity/NUMA and
cross-hardware tail-latency qualification remain open. Hosting owned steps is
not a resident sequence scheduler or automatic batch-execution engine.

Optional verified CPU-affinity policies and their separate model comparison are
in [WORKER_PLACEMENT.md](WORKER_PLACEMENT.md). Existing scaling reports above
retain their original inherited-affinity scope and build hashes.

[NUMA_MEMORY.md](NUMA_MEMORY.md) adds independent optional worker task-memory
policy. It applies to new page allocations and does not relocate preexisting
weights/KV or establish NUMA-resident sequence scheduling.
