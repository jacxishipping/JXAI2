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

Graph and decoder requests use the same atomic global payload budget. Submission
reserves the decoder's full step limit plus `tokens.capacity() * 4` bytes. Each
request conservatively includes full weights and any shared slab; those shared
allocations are deliberately not deduplicated for admission. This is safe but
can reject work that a deduplicated shared-session planner could admit.

When execution finishes, admission shrinks to retained decoder payload, owned
tokens and actual logits capacity (zero logits on model error). Holding a
`DecoderExecution` retains that reservation, even after the pool drops.
`into_parts()` releases it: state and outputs transferred to direct caller
ownership are outside pool admission and require caller-side accounting.
The pool is not an RSS or caller-lifetime memory limiter. Metadata, report
vectors, queue/Arc/Mutex overhead and kernel stack frames are excluded.

`reserved_payload_bytes()` observes current reservations. `DecoderTiming` exposes
submission-entry-to-worker-step-start (`queue_wait`, including admission/handoff)
and checked-step `execution` durations. Their sum ends at step completion before
lease shrink and result transport. It excludes caller observation delay; timing
is diagnostic rather than a response-time guarantee.

## Validation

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
shared-slab contention, global deduplicated admission, worker affinity/NUMA and
cross-hardware tail-latency qualification remain open. Hosting owned steps is
not a resident sequence scheduler or automatic batch-execution engine.

Optional verified CPU-affinity policies and their separate model comparison are
in [WORKER_PLACEMENT.md](WORKER_PLACEMENT.md). Existing scaling reports above
retain their original inherited-affinity scope and build hashes.

[NUMA_MEMORY.md](NUMA_MEMORY.md) adds independent optional worker task-memory
policy. It applies to new page allocations and does not relocate preexisting
weights/KV or establish NUMA-resident sequence scheduling.
