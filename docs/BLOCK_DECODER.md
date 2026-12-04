# Block-backed incremental decoding

`IncrementalDecoder::new_with_blocks(weights,budget,block_tokens)` explicitly
selects block-backed FP32 K/V with tiled online attention. It supports the same
FP32/Q4_0/Q8_0 weights, step, chunked prefill, greedy generation and cancellation
entry points as the contiguous decoder. The default constructor remains the
contiguous full-row reference; `new_with_attention(...,Online)` uses contiguous
online attention.

```sh
cargo run --release -p rci-runtime --example llama-generate --locked -- \
  /path/to/stories260K.gguf 1,403,407 16 256 256 blocks16 2
```

The example's `blocks16` mode uses sixteen tokens per block. The library accepts
other positive block sizes, including non-powers of two. Unsupported model and
weight formats retain the existing loader errors.

## All-layer transaction

After validating all input IDs and context and checking cancellation, each step
leases **every layer's** additional blocks before allocating activations or
executing kernels. `KvBlockPool::reserve_layers` requires a nonempty synchronized
group from the same pool, identical lengths/start/context/capacity, and enough
remaining context and free blocks. The guard exclusively borrows those caches;
its `caches()` accessor permits immutable reads only. Reservations perform
fallible metadata allocation before removing any block from the free list.

Each layer attends over committed blocks followed by staged new K/V. Neither
the committed tail block nor the leased blocks are written during computation.
No full-prefix K/V concatenation is allocated. The online core resolves a
contiguous K/V row once outside the channel loop, supporting both scattered
blocks and contiguous stages. Strided stages retain a checked fallback.

After finite final logits and the final cancellation checkpoint, commit validates
all staged layer counts, positions, shapes and finite values before any write.
It then transfers the reserved blocks, writes all K/V and commits all layer
lengths under one slab lock. There is no payload allocation or cancellation
poll inside this final write phase. The decoder updates its sequence length
after the successful group commit.

Any returned execution, budget, cancellation or commit error drops the guard,
returning all leased blocks without changing previously committed K/V, lengths
or old block ownership. Available block identities/counts are restored; free-list
ordering is an implementation detail. Successful earlier prefill chunks remain
committed and appear in `PrefillError::committed_tokens` as before. Cancellation
after the last checkpoint may return success. There is no asynchronous abort or
hard response-time guarantee.

## Shared pools and accounting

`new_with_blocks` eagerly allocates a private slab covering
`ceil(context/block_tokens) * layers` blocks. Acquiring blocks lazily does not
reduce that retained slab RAM. A partial final block adds padding. The decoder
charges the actual combined slab capacity plus its owned weights and cumulative
step temporaries against its payload budget. Metadata, allocator overhead,
borrowed IDs and caller-retained outputs remain excluded.

`new_with_block_pool(weights,budget,pool.clone())` instead shares an existing
slab. Pool head counts and K/V widths must match the model; each individual
layer's maximum rounded context must fit the whole pool. The pool may have fewer
blocks than all sequences/layers would need if simultaneously full. A step that
cannot lease its entire layer group returns `DecoderError::BlockCache` wrapping
`BlockCacheError::Exhausted { needed, available }` before kernels or mutation.
Retry after another sequence resets/drops can succeed. No request waits
implicitly for block availability.

Each decoder conservatively charges the **whole shared slab** to its own budget.
Summing decoder budgets would therefore double-count shared storage. Use the
pool's `retained_payload_bytes` once for aggregate slab accounting, plus each
decoder's private allocations and active/output memory. The explicit
`new_shared_with_block_pool` constructor can also share immutable weights; count
each weight owner once. See [SHARED_WEIGHTS.md](SHARED_WEIGHTS.md).

`block_cache_stats()` returns `None` for contiguous storage and shared pool
metrics for block storage. `reserved_blocks` counts in-flight layer leases;
`used_blocks` includes both those leases and committed cache ownership. Free
blocks plus used blocks equal the configured total. A lease holds block slots,
not extra RAM beyond the already allocated slab.

`reset()` returns `Result<(),DecoderError>`. It zeros and releases all of this
decoder's layer blocks under one lock, restores length zero and retains weights
and slab allocation. A poisoned pool returns an error without resetting any
layer or the decoder length. Dropping a decoder releases its committed blocks;
other pool/cache handles keep the slab alive. This extends the provisional
pre-1.0 API: callers must handle reset's result, the new `BlockCache` error,
`reserved_blocks` statistic and `block_attention_reports` output field.

`DecodeOutput::block_attention_reports` identifies direct block/staged attention
by query/key counts, query/KV heads and head width. It is separate from FP32
registry selections and direct compressed-weight reports. Each report vector
preserves its own execution order; they are not one combined execution trace.

## Correctness evidence

```sh
cargo test -p rci-attention --test blocks --locked
cargo test -p rci-runtime --lib --test blocked_decoder --test quantized_decoder --locked
RCI_STORIES260K=/path/to/stories260K.gguf \
RCI_QUANT_STORIES_DIR=/path/to/qualified-quantized-models \
  cargo test -p rci-runtime --test llama_checkpoint --test quantized_checkpoint --locked -- --ignored
```

Tests cover concurrent leases excluding other requests, dropped/invalid final
stages returning every lease, late invalid layers preserving earlier tails,
shared-pool exhaustion and retry after another decoder resets, and exact
contiguous-online logits across 72 head/layer/block/partition configurations.
A 97-token prompt crosses tile/block boundaries, followed by generation and a
cancelled pending token. Compressed/mixed Q4_0/Q8_0 tests compare expanded weights.
Deterministic tests inject cancellation at **every** decoder checkpoint for all
three storage/attention modes, comparing every layer's K/V and pool counts before
retry. A final-logit allocation budget failure also returns all layer leases.

Optional pinned stories260K regressions now cover block-backed generation with
three-token blocks, prompt chunks of 1/2/16 and the existing reference token IDs
for FP32, Q4_0 and Q8_0. The source/reference provenance and tiny-model quality
limitations remain those in [LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md) and
[QUANTIZED_QUALIFICATION.md](QUANTIZED_QUALIFICATION.md).

## Local prefill measurements

The [raw Rust report](qualification/stories260k-block-prefill.json) records an
AMD EPYC x86-64 host, Rust 1.85 release build, source/build hashes, all samples,
all 512 final logits and payload metrics. Each case uses two warmups and ten
measurements, one calling thread, a synthetic repeated token-ID prompt, context
256 and a fixed case order without CPU affinity. These are local observations.

| Prompt tokens | Chunk | Contiguous online ms | Blocks16 online ms | Contiguous payload bytes | Block payload bytes |
|---|---|---|---|---|---|
| 16 | 16 | 1.070 | 1.004 | 2,002,112 | 1,981,632 |
| 64 | 64 | 5.235 | 4.987 | 3,511,360 | 3,429,440 |
| 64 | 16 | 5.550 | 5.455 | 2,063,680 | 1,981,760 |
| 128 | 128 | 13.608 | 13.266 | 5,523,520 | 5,359,680 |
| 128 | 16 | 14.943 | 15.100 | 2,145,600 | 1,981,760 |

Payload is the maximum conservative cumulative step payload, including weights
and the full slab, excluding metadata/allocator overhead/RSS. Block decoding
removes the two full-prefix allocations per layer; this is also asserted exactly
in synthetic tests. The 128-token chunk16 case uses less payload but remains
slightly slower than contiguous online in this run. Block selection is explicit;
there is no automatic claim that it is always faster.

Timing includes validation, temporary and lease-metadata allocation, kernels,
all-layer commit and output construction. It excludes loading, decoder/slab
construction, reset, checksum/verification and output drop. Full prefill computes
all prompt logits; chunked mode keeps only the last chunk's logits. Shared-pool
lock contention and concurrent tail latency are not measured here.

The [pinned llama.cpp comparison](qualification/stories260k-block-prefill-reference.json)
checks every case's final probability distribution and next greedy ID, verifies
all prompt tokens were evaluated on every reference timing sample, and records
reference source/binary/library hashes. Reference prompt medians were 1.5825,
6.042 and 12.0225 ms at 16/64/128 tokens. Scope differs: the reference normally
retains only final-prompt logits. These ratios do not compare identical end-to-end
work or establish a universal ranking; the configuration and caveats from
[CHUNKED_PREFILL.md](CHUNKED_PREFILL.md) apply.

An initial implementation performed block lookup inside the channel loop and
was slower. Its [Rust report](qualification/stories260k-block-prefill-initial.json)
and [reference report](qualification/stories260k-block-prefill-reference-initial.json)
are retained. Resolving each row once reduced the observed blocks16 chunk16
128-token median from 27.593 to 15.100 ms. Outputs match exactly across the
initial/final reports. These sequential runs have no fixed frequency/thermal or
background-load controls, and are not statistical equivalence evidence.

The [initial source patch](qualification/block-decoder-initial.patch), applied
to commit `5ab1eb3`, reconstructs the exact source SHA-256 recorded in the initial
report. The final implementation's source hash is in the final report. Reproduce
with the corresponding source and pinned model:

```sh
cargo run --release -p rci-bench --example prefill-model --locked -- \
  /path/to/stories260K.gguf > rust-prefill.json
python3 scripts/compare_prefill.py --rust-report rust-prefill.json \
  --model /path/to/stories260K.gguf --reference-source /path/to/pinned/llama.cpp \
  --server /path/to/pinned/llama-server --work-dir /tmp/prefill-reference \
  --output reference-prefill.json
```

Packed GEMM/shape selection and shared weight ownership are now implemented in
separate documented slices. M5/M6 remain open for shared-weight worker
hosting, fused multi-sequence execution, affinity/NUMA placement and measured
thread scaling/concurrent tail latency. The slab mutex still serializes attention
and this slice supplies no multi-request throughput claim.

Owned block-backed steps can now run through the bounded worker pool; see
[DECODER_POOL.md](DECODER_POOL.md). Its first scaling reports use private
contiguous KV, so they do not establish shared-slab contention performance.
