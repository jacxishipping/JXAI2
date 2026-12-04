# Bounded KV cache baseline

`rci_attention::cache::KvCache` owns preallocated FP32 keys and values for one
attention layer. `KvCacheConfig::new(capacity,kv_heads,key_width,value_width,
start,context)` requires positive dimensions and validates the entire configured
position range and byte arithmetic before allocation. `logical_bytes()` exposes
the minimum payload requirement. `KvCache::new(config,max_bytes)` allocates with
fallible tensor reservations and checks combined actual retained K+V capacities.
Metadata, scratch, queries, outputs and other caches/layers are outside that
per-cache budget. This is not a process RAM reservation or runtime pool lease.

`append(position,k,v)` requires the next contiguous absolute position and shapes
`[chunk,kv_heads,key_width]` / `[chunk,kv_heads,value_width]`. It checks shape,
remaining capacity and every finite value before copying logical strided inputs
and committing the new length once. Failed appends leave committed content and
length unchanged. It neither reallocates payload nor evicts old tokens. Keys
must already have their desired RoPE applied; the cache does not rotate them.
Empty chunks at the expected position are accepted. There is no padding mask.

`keys()` and `values()` expose checked immutable views of the committed prefix.
Safe borrows prevent append/reset while a prefix view remains in use. Uncommitted
capacity is not exposed. `attend(q,query_start,scale,scratch,out)` executes the
existing causal reference against that prefix, with explicit positions and
caller-owned f64 scratch. It cannot append or mutate the cache. Attention failure
preserves cache and follows the reference's output/scratch validation contract.
`attend_with_config(q,config,scratch,out)` additionally accepts an explicit
sliding mask. Its key origin/context must match the cache; masked old keys
remain stored and budgeted. [Mistral qualification](MISTRAL_GGUF.md) documents
the shared contiguous/block/window contracts.

`len`, `is_empty`, `remaining`, `next_position` and `retained_payload_bytes` make
state and capacity observable. Reset zeroes the complete K/V backing buffers and
restores the configured initial position, retaining allocation for reuse. Drop
releases ownership. Reset differs from Session::reset, which releases all
per-run allocations. Zeroing on reset is ordinary memory writes, not a secure
wipe guarantee. Configuration and starting position stay fixed.

Four integration tests cover twelve combinations of MHA/GQA/MQA and chunk
partitioning, comparing cached outputs exactly with full causal prefill at a
nonzero initial position. Tests also cover unchanged capacity, reset/reuse,
late invalid values, wrong positions/shapes, capacity exhaustion, combined byte
budgets, arithmetic/context errors, strided/broadcast chunks and failed attention
preservation. All implementation is safe Rust using existing tensor primitives.

The explicit [incremental decoder](INCREMENTAL_DECODER.md) composes these caches
with multi-layer transactions, projection/RoPE/logit execution and an aggregate
payload budget. [Cooperative cancellation](CANCELLATION.md) preserves committed
cache state. A separate [shared block KV pool](BLOCK_KV.md) now supports lazy
per-sequence block acquisition, recycling and direct block attention. The
incremental decoder can explicitly opt into [block-backed decoding](BLOCK_DECODER.md).
Worker-pool integration,
eviction and broader model qualification remain separate work.
