# Cooperative request cancellation

`rci_runtime::cancellation::CancellationToken` is a cloneable, thread-safe,
one-way flag. Clones cancel the same request; independent tokens do not affect
one another. `cancel()` is idempotent. There is no reset: create a fresh token
for a new request or retry, so another holder cannot accidentally lose a signal.
The flag publishes no request data and uses relaxed atomic loads/stores.

```rust
use rci_runtime::cancellation::CancellationToken;
let token = CancellationToken::new();
let controller = token.clone();
std::thread::spawn(move || controller.cancel()).join().unwrap();
assert!(token.is_cancelled());
assert!(!CancellationToken::new().is_cancelled());
```

Cancellation is cooperative, not a hard deadline or thread interruption. Input
validation, a running allocation/kernel and the final all-layer cache commit
are not interrupted. A signal arriving after the final cancellation checkpoint
may return success; cancellation does not revoke a completed result. Other
validation/execution failures can win a race with cancellation. There is no
per-element polling, OS signal handler, timeout timer or asynchronous abort.

## Decoder and generation

| Entry point | Checkpoints | Cancelled state |
|---|---|---|
| `step_cancellable(ids,token)` | After input validation, before allocations/operators, immediately before cache commit | `DecoderError::Cancelled`; all previously committed K/V and sequence length preserved |
| `prefill_chunked_cancellable(prompt,chunk_tokens,token)` | Decoder checkpoints in every chunk | `PrefillError` with `source = DecoderError::Cancelled` and exact committed prompt count; earlier chunks survive |
| `GreedyGenerator::new_cancellable` | Decoder checkpoints during prompt setup | Decoder state preserved on cancelled single-step setup |
| `GreedyGenerator::new_chunked_cancellable` | Chunked prefill checkpoints | Committed prompt progress exposed by `GenerationError::Prefill` |
| `next_token_cancellable(token)` | Decoder checkpoints for the selected token | Pending logits, generated count, stop state and committed cache preserved |

Preflight validation precedes cancellation checks. Prefill validates the entire
prompt before mutating state; invalid stop IDs reject before generator setup.
Decoder temporaries and staged K/V drop on cancellation. Cache append validation
finishes before the final cancellation checkpoint for contiguous caches. Block
caches lease all layers up front, attend over staged K/V, and revalidate all
stages during final commit. A cancellation/error drops the lease without changing
old tails or lengths. There are no cancellation
checks between layer appends. This preserves the existing all-layer transaction.
It applies to both attention backends and FP32/Q4_0/Q8_0 storage paths.

Retry a failed generation step with a fresh token (or `next_token()`) to select
the same pending token. For interrupted chunked setup, retry only the uncommitted
prompt suffix, as described in [CHUNKED_PREFILL.md](CHUNKED_PREFILL.md). Calling
`next_token_cancellable` on a generator already stopped returns `None`, even if
the supplied token is cancelled; cancellation does not overwrite its stop reason.
Non-cancellable entry points retain their behavior and do not inspect a token.

## Graph execution, sessions and pool

`ExecutionPlan::execute_cancellable(inputs,tokens,registry,cancellation)` checks
after validation, between nodes and before publishing storage. Cancellation
returns `RuntimeError::Cancelled` without partial results. Borrowed inputs remain
owned by the caller. `Session::run_cancellable` consumes owned inputs/tokens,
clears previous outputs, and enters `Failed` with zero retained payload/reports
on cancellation. A fresh run can reuse the same plan/session.

Every `JobHandle` supports `cancel()` and `cancellation_token()`, including jobs
submitted through the existing pool methods. A token clone may be moved to a
controller thread while another thread calls `wait()`. For a caller-created
shared token, use `try_submit_cancellable` or
`try_submit_with_tokens_cancellable`. A pre-cancelled submission rejects after
input validation and before acquiring a pool payload lease.

Cancelling a queued job does **not** remove it from the FIFO channel or free its
admission reservation immediately. A worker must dequeue it, observe the flag,
and drop the inputs/lease. It continues occupying its queue slot and budget
until then. An active graph checks between nodes; cancellation drops intermediate
storage and releases the lease, returning
`PoolError::Execution(RuntimeError::Cancelled)`. Published successful results
retain their payload lease until dropped as before. Dropping a handle abandons
observation and does not implicitly cancel. Pool drop still drains and joins
accepted jobs; it has no timeout and does not automatically cancel them.

Graph worker pools do not yet host owning incremental decoder sessions. This
slice does not introduce affinity/NUMA placement or an async scheduler.
[Block-backed decoding](BLOCK_DECODER.md) supports cancellation with all-layer
lease rollback. [Bounded batch formation](BATCHING.md) can prune queued cancellations
and carry tokens into worker-pool jobs; it does not fuse model execution.
M6 remains incomplete.

## Verification

Deterministic unit tests inject a cancellation decision at every decoder
checkpoint for both attention backends, including the final precommit check.
They compare every layer's K/V bytes, lengths, retained payload and successful
retry with an uncancelled oracle. Another test cancels within a later prefill
chunk, verifies the exact committed prefix and retries the remaining suffix.
Graph tests cancel at all node/publication boundaries and preserve borrowed
inputs. Public tests use cross-thread shared tokens, verify generation pending
state, session cleanup and reuse. A worker held by a channel handshake makes
queued cancellation deterministic: tests prove queue/budget retention before
dequeue, release on cancellation and successful subsequent work. No sleeps are
used to assume a request is running. These tests establish state/resource
contracts, not a maximum cancellation response time or measured tail latency.

```sh
cargo test -p rci-runtime --lib --test cancellation --locked
```

`DecoderError::Cancelled` and `RuntimeError::Cancelled` extend the provisional
pre-1.0 error enums; exhaustive caller matches must be updated. No stable API or
release qualification is claimed.
