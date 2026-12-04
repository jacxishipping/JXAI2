# Shared block KV ownership

`rci_attention::blocks::{KvBlockConfig,KvBlockPool,BlockKvCache}` provides a
bounded FP32 key/value slab shared by independent sequences for one layer.
Caches acquire fixed-size blocks as they grow and return them on reset/drop.
Block-backed attention reads the scattered blocks directly through the same
tiled online-softmax implementation as contiguous attention. It allocates no
contiguous full-prefix copy or full score row.

```rust
use rci_attention::blocks::{KvBlockConfig, KvBlockPool};
use rci_tensor::{OwnedTensor, TensorShape};
let config = KvBlockConfig::new(4, 16, 1, 2, 2)?;
let pool = KvBlockPool::new(config, config.logical_bytes())?;
let mut cache = pool.new_cache(64, 0, 64)?;
let kv = OwnedTensor::from_vec(TensorShape::new(&[1, 1, 2])?, vec![1f32, 2.], 8)?;
cache.append(0, &kv.view(), &kv.view())?;
assert_eq!(cache.allocated_blocks(), 1);
assert_eq!(pool.stats()?.free_blocks, 3);
cache.reset()?;
assert_eq!(pool.stats()?.free_blocks, 4);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Allocation and admission

`KvBlockConfig::new(blocks,block_tokens,kv_heads,key_width,value_width)` rejects
zero dimensions and overflow. `logical_bytes()` is the minimum combined FP32
K+V payload. Pool construction eagerly allocates/zeroes two slabs with fallible
tensor reservations and checks their **actual retained capacities** together
against `max_payload_bytes`. The free-block table is also reserved fallibly.
Metadata, Arc/Mutex overhead and allocator overhead are outside this budget.
This is process-local storage, not a global memory reservation or NUMA policy.

Pool cloning shares the slab. `new_cache(capacity,start,context)` validates the
entire absolute position range and requires the rounded block capacity to fit
within the pool. It reserves the cache's maximum block-table metadata fallibly,
but claims no payload blocks initially. Several caches may each advertise the
full pool capacity; that is a per-sequence bound, **not** an advance guarantee
that all can fill simultaneously. No append allocates metadata or payload.

`append(position,k,v)` expects the next absolute position and finite logical
views `[chunk,G,D]` and `[chunk,G,E]`. All shapes, positions, remaining context,
finite values and available blocks validate before acquiring any new block or
modifying an existing partial block. Insufficient capacity returns
`BlockCacheError::Exhausted { needed, available }`; previous data, sequence
length, block ownership and free-list counts remain unchanged. After another
cache resets/drops, retrying the same append can succeed. Empty appends at the
expected position are accepted. Keys must already have RoPE applied.

`reset()` zeroes complete owned blocks, including tail padding, returns them to
the pool and restores the original position. `drop` performs the same block
cleanup. Zeroing is ordinary writes, not a secure-erasure guarantee. Reset/drop
does not release slab RAM: free blocks remain allocated for reuse. The slab is
released when the last pool/cache handle drops. No raw block handles or mutable
slab views escape, and caches cannot be cloned. There is no prefix sharing,
eviction, sliding window or externally addressable stale block handle.

## Attention and observation

`attend(q,query_start,scale,scratch,out)` supports causal MHA/GQA/MQA and unequal
key/value widths. It validates positions, all query values, output shape and
workspace before writing. Committed K/V remain finite by construction.
Scratch is `E + min(committed_tokens,32)` f64 elements, or zero for empty queries.
Scratch beyond that prefix remains untouched. FP64 dot products/softmax/value
accumulation match the contiguous online path exactly for the tested inputs.

`copy_committed(k,v)` exports into two caller-owned views with shapes matching
the complete committed prefix. It validates both destinations before writing
either. This is diagnostic/export functionality; attention does not call it.

| Observation | Meaning |
|---|---|
| `pool.stats().retained_payload_bytes` | Actual K+V slab capacities, including all free blocks |
| `pool.stats().{total_blocks,free_blocks,used_blocks}` | Shared block ownership counts at the locked observation |
| `pool.stats().reserved_blocks` | In-flight all-layer leases, included in used blocks |
| `cache.reserved_payload_bytes()` | Logical payload in this cache's blocks, including tail padding |
| `cache.allocated_blocks()` | Blocks currently held by this cache |
| `cache.len()/remaining()/next_position()` | Committed tokens, remaining configured capacity, exclusive absolute end |

Per-cache logical reservations do not include allocator spare capacity or free
blocks. Summing them does not measure total retained RAM; use pool slab stats.
These metrics exclude block tables, queries, outputs, scratch, model weights and
other layers. Block size trades tail padding against table/indexing overhead;
this implementation does not tune it automatically.

## Concurrency and integration limits

A single mutex serializes slab append, attention, export, reset and metrics.
Independent caches may be moved to worker threads safely; their block ownership
and values remain isolated. Holding the lock through attention prevents another
cache from mutating/recycling the slab during reads. This is a safe foundation;
it provides no parallel attention throughput claim, affinity or NUMA placement.
Public operations reject a poisoned lock with a structured error. Drop recovers
the guard only for cleanup; it does not make the poisoned pool usable again.

`reserve_layers(caches,tokens)` now leases all additional blocks for a synchronized
layer group. The guard exclusively borrows those caches, exposes immutable
prefixes, and returns its blocks on drop/error. `commit(staged)` validates every
layer before any write, then transfers all leases and commits under one lock.
`attend_staged` reads a committed prefix followed by an uncommitted chunk without
changing either. `reset_layers` clears a group under one lock. See the
[block-backed decoder](BLOCK_DECODER.md) for runtime integration, cancellation,
shared-pool admission, metrics and measured limits. Worker-pool decoder hosting,
shared weights, affinity/NUMA and concurrent tail latency remain open. No stable
public API is claimed.

## Verification

```sh
cargo test -p rci-attention --locked
```

Seven new tests cover 96 combinations of lengths/block sizes/head grouping,
chunked growth across physical gaps, exact contiguous-online agreement and
causal-reference tolerances, strided/broadcast inputs, padded outputs, maximum
absolute positions, malformed inputs and insufficient scratch preserving
outputs, exhaustion with an existing partial block, retry, reset/drop zeroing,
poisoned-lock cleanup and four concurrent sequences repeatedly filling/resetting
a shared pool. Additional transaction tests cover lease contention, concurrent
reservations, drop/invalid-commit rollback and staged attention. The module and
transaction examples are doctests. Existing contiguous and
online-attention tests remain enabled.

The shared online core also received a local before/after diagnostic using
`compare-attention` on the same host and identical input hashes. Raw samples,
build/source hashes and scope are in
[block-kv-online-regression.json](qualification/block-kv-online-regression.json).
The baseline is an archive of commit `ef1a5ee`; archive builds have unknown git
metadata, so its commit is recorded separately in the report. An initial unpinned
pair included a 1.345 new/old median ratio for the smallest prefill case; the
unchanged reference control also slowed in that run. That observation is
preserved. Five further alternating pairs bound to one allowed CPU on this AMD
EPYC host have ratios of median run medians from 0.986 to 1.007, with identical
output checksums. Per-pair ratios and every raw sample remain available.
Shared-host background load, frequency and temperature were not controlled.
These observations do not establish statistical equivalence or block-cache/model
speed improvements. Build on both revisions with:

```sh
cargo run --release -p rci-bench --example compare-attention --locked
```

For the repeated diagnostic, run each built `compare-attention` binary in a
child process bound to the minimum CPU from `os.sched_getaffinity(0)` using
`os.sched_setaffinity`. Alternate baseline/after and after/baseline for five
pairs. Each binary records three warmups and twenty measured samples per
backend/workload. The artifact records the selected logical CPU, invocation
order, source/build hashes, raw reports and median-of-run-medians calculations.
