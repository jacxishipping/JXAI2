# Bounded batch formation and length bucketing

`rci_runtime::batching::BatchQueue<T>` owns a bounded queue of caller payloads.
It groups compatible requests by length and returns ownership to a downstream
executor. This is a scheduler building block for variable-length experiments;
it does not concatenate tensors, allocate padding, share decoder weights, or
provide vectorized multi-sequence attention.

```rust
use rci_runtime::batching::{BatchConfig, BatchQueue, BatchRequest};
use rci_runtime::cancellation::CancellationToken;
let mut queue = BatchQueue::new(BatchConfig {
    queue_capacity: 16,
    max_queued_payload_bytes: 4096,
    max_batch_requests: 4,
    max_padded_tokens: 64,
}).unwrap();
for (id, tokens) in [17u32, 8, 20].into_iter().enumerate() {
    queue.try_enqueue(BatchRequest {
        compatibility_key: 1,
        tokens,
        payload_bytes: u64::from(tokens) * 4,
        cancellation: CancellationToken::new(),
        payload: id,
    }).unwrap();
}
let batch = queue.select();
assert_eq!(batch.requests.iter().map(|r| r.payload).collect::<Vec<_>>(), [0, 2]);
assert_eq!(batch.useful_tokens, 37);
assert_eq!(batch.padded_tokens, 40);
assert_eq!(queue.len(), 1);
assert_eq!(queue.queued_payload_bytes(), 32);
```

## Selection policy

Every `select()` first removes observed cancellations, returning their owned
requests separately in queue order. It then anchors on the oldest live request.
Candidates must have the same caller-supplied compatibility key and length
bucket `[2^k, 2^(k+1))`. A key must distinguish model, execution phase, dtype,
layout and any other downstream compatibility requirements. The queue cannot
verify the meaning of arbitrary payloads or keys.

Selection scans in FIFO order until the request-count limit or padded-token
limit is reached. Padded tokens are `max(actual lengths) * selected count`,
not the sum of useful tokens or the bucket's upper boundary. The first matching
candidate that cannot fit ends that selection; it is not overtaken by a later
candidate in the same bucket. Other buckets remain queued. Selecting immediately
with one request returns a singleton: there is no batching timer or minimum
occupancy requirement. New arrivals cannot postpone the oldest live request;
with a fixed queue of N requests, every live request is selected within N calls.
This establishes scheduling fairness, not a wall-clock latency bound.

## Admission, ownership and cancellation

Queue capacity is 1..=1024, batch count is 1..=queue capacity and the padded-token
limit is nonzero. Requests need a nonzero u32 length fitting that limit.
Invalid lengths reject before cancellation, count and payload-budget checks.
Payload addition is checked for overflow. `BatchRejection<T>` preserves the
request and reports `BatchError`; callers can retry, reject or shed load without
losing accepted or rejected state.

`payload_bytes` is a caller-provided estimate. It should include capacities of
owned buffers relevant to the caller's admission policy. The queue cannot
measure `T`, and its accounting excludes metadata, shared weights, worker
workspace and allocator overhead. `queued_payload_bytes()` includes all pending
requests, including cancelled requests until `select()` removes them. Selected
and cancelled payloads are transferred to the caller and stop counting toward
the **queue** budget. They remain allocated until their new owner drops them.
This metric is not a global memory reservation or RSS measurement.

The queue has a single owner; an application may put it behind a mutex. Tokens
can be cancelled from another thread. Cancellation racing after the scan can
still return a request in the selected batch. Pass its token to the downstream
cancellable executor to observe late signals. Queue drop drops pending payloads;
it does not signal token clones held elsewhere.

For `WorkerPool`, submit each selected payload using
`try_submit_cancellable`/`try_submit_with_tokens_cancellable`, carrying its
token. The pool applies its own active/result payload reservation and bounded
queue. Handle pool rejection explicitly; it consumes submitted inputs, unlike
batch-queue rejection. Holding a formed batch does not reserve pool capacity.
The integration test executes variable-length graphs on two workers, compares
each result with direct execution, and verifies all pool reservations release.
No combined matrix operation or throughput gain is claimed by this experiment.

## Verification and remaining work

```sh
cargo test -p rci-runtime --test batching --locked
```

Tests cover oldest-first fairness across keys and buckets, padding amplification,
batch-count/token caps, invalid configurations and lengths, overflow-safe byte
admission, ownership on rejection, cross-thread cancellation, exact queue
accounting, and variable-length execution through the bounded pool. A matrix of
token and batch limits verifies every accepted request is returned exactly once.

M5/M6 remain open for fused multi-sequence execution, incremental decoder pool
hosting, all-layer [block KV](BLOCK_KV.md) transactions, measured batching throughput/tail latency, and
topology/NUMA placement. The new batching API is provisional before v1.0.
