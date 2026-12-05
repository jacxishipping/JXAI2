# Explicit incremental decoder

`rci_runtime::decoder` executes the same explicit pre-norm transformer convention
as the synthetic full-sequence graph. It accepts validated owning FP32 tensors or Q4_0/Q8_0 matrices;
it does not infer a checkpoint architecture. Run the synthetic parity example:

```sh
cargo run -p rci-runtime --example incremental-transformer --locked
```

`DecoderConfig` specifies vocabulary, query/KV head counts, head width, FFN hidden
width, layer count, context, RMS epsilon and validated RoPE settings. Query heads
must be divisible by KV heads. Projections use `[input,output]` storage.
`DecoderWeights::new` requires exactly: embedding; nine tensors per layer
(attention norm, Q, K, V, O, FFN norm, gate, up, down); final norm; output projection.
It checks every shape and finite value and bounds actual retained tensor capacity.
`DecoderWeights::from_mixed` accepts `DecoderWeight::F32` and
`DecoderWeight::Quantized(OwnedQuantMatrix)`. Compressed projections use
`[output,input]` rows; embeddings use `[vocabulary,width]` in both forms.
Normalization weights must be FP32. Q4_0/Q8_0 input widths must contain
complete 32-element blocks; F16/BF16 have one element per two-byte block, with
F16 widened exactly to FP32. Compressed bytes remain owned and immutable.

`IncrementalDecoder` shares immutable weights through Arc and owns one K/V cache per layer,
starting at position zero. `step(&[u32])` requires a nonempty chunk that fits the
remaining context and vocabulary. It runs embedding, normalization, projections,
RoPE at the current absolute position, causal grouped attention over committed
prefix plus current chunk, residual/FFN blocks, final normalization and logits.
New K/V are staged until final logits are finite and every append validates.
Any returned error preserves all committed cache content and lengths, allowing
retry. Commit performs no payload allocation. `NonFiniteLogits` identifies
arithmetic overflow even when all weights are finite.

The returned `DecodeOutput` owns `[chunk,vocabulary]` logits independently of
state. It includes the starting position, kernel selection reports and a
conservative payload byte count. `quantized_reports` separately records direct
scalar compressed operations (format, operation and dimensions); `reports`
contains only FP32 registry selections. Each vector preserves its own execution
order; together they are not a single ordered trace. This adds a field to the
provisional pre-1.0 output API. `block_attention_reports` records direct staged
block attention separately. Prefix concatenation copies are direct tensor
copies and do not generate kernel reports. `reset()` now returns
`Result<(),DecoderError>`: it zeroes caches, restores position zero and retains
slab allocation and immutable weights, returning block slots for reuse. A
poisoned block pool preserves all layers/length and returns an error.

The decoder byte limit covers owned weights, all full-capacity caches and actual
capacities of every FP32 temporary plus f64 attention scratch allocated during a
step. Temporaries are charged cumulatively even after they drop, so this is a
conservative upper bound rather than a peak-memory reuse planner. Metadata,
reports, allocator overhead, borrowed input IDs and previously returned outputs
owned by the caller are excluded. This is not process RAM accounting or a worker
pool lease. Default caches are contiguous; each step copies old prefixes into
attention inputs. [Block-backed decoding](BLOCK_DECODER.md) is an explicit option
that removes those copies using all-layer leases and staged online attention.
It conservatively charges the entire slab, including a shared slab, to the
decoder budget. Explicit [sliding-window masking](MISTRAL_GGUF.md) is available
through immutable `DecoderWeights::with_sliding_window`; all K/V remains stored
and budgeted. There is no eviction or ring-buffer implementation.

Five integration tests cover 64 combinations of MHA/GQA/MQA, head width, depth
and chunk partitioning against full-sequence logits (the graph itself has an
independent f64 reference test). They also check reset/reuse, output ownership,
context admission, bad token IDs, finite-weight overflow, weight validation,
constructor limits and retry after budget failure following successful decoding.

Compressed decoder tests compare Q4_0/Q8_0 and mixed weights to expanded FP32
references across chunks and reset, and check payload admission. The separate
[Llama GGUF adapter](LLAMA_GGUF.md) maps supported files into these weights.
Qualified original Llama SPM and Qwen2 byte BPE tokenizers are available; see
[SPM_TOKENIZER.md](SPM_TOKENIZER.md) and [QWEN2_TOKENIZER.md](QWEN2_TOKENIZER.md).
Broader tokenizer compatibility, stochastic sampling and optimized compressed
execution remain open. Bounded decoder hosting is described below.
Bounded greedy token-ID generation is available; see [GENERATION.md](GENERATION.md).

`new_with_attention(..., AttentionBackend::Online)` opts into
[tiled online attention](ONLINE_ATTENTION.md), with `head_width + min(keys,32)`
f64 scratch elements. The default retains the full-row reference. Reports
identify the selected attention operation; scratch is charged to the same budget.

`prefill_chunked` appends prompts with a bounded token chunk size and retains
only the last chunk output. Execution failures report committed progress; see
[chunked prefill](CHUNKED_PREFILL.md) for retry semantics and measured payload bounds.

`step_cancellable` checks a shared one-way request token between operations
and immediately before all-layer commit. A cancelled step preserves cache state;
see [CANCELLATION.md](CANCELLATION.md).

Explicit shared-weight constructors and ownership/accounting examples are in
[SHARED_WEIGHTS.md](SHARED_WEIGHTS.md). Existing owning constructor signatures
remain available; admission still charges the full weight payload per decoder.

[DECODER_POOL.md](DECODER_POOL.md) documents bounded owned-step execution on
worker threads, sequence ownership on rejection/error and reservation transfer.

## Optional projection/output biases

The main tensor ordering and DecoderConfig fields remain unchanged.
`DecoderWeights::from_mixed_with_biases` adds immutable F32 Q/K/V triples and
optional output bias with capacity-based payload accounting. Q/K/V additions
precede RoPE; output addition precedes finite-logit validation and cache commit.
They apply in place to existing temporaries and identify themselves through
`DecodeOutput.bias_reports`. Existing constructors remain bias-free. See
[QWEN2_GGUF.md](QWEN2_GGUF.md) for shape/error contracts, tests and supported
checkpoint scope.

## Gemma 3 text policy

`DecoderWeights::from_gemma3` adds the explicit [Gemma 3](GEMMA3_GGUF.md)
computation. Embedding/residual width may differ from `heads * head_width`;
`embedding_width()` reports it without changing the existing `DecoderConfig`
fields or Llama/Qwen/Mistral constructors. The profile declares local RoPE,
positive sliding window and full-attention interval. Four additional F32 norm
vectors per layer cover Q/K heads and attention/FFN output branches. All supplied
norms are shifted GGUF multipliers, with no hidden addition by the runtime.

Gemma scales embeddings, normalizes Q/K heads before split-half rotary, alternates
local/global masking and rotary bases, applies post-branch RMS before residuals,
and uses tanh GeGLU. Scalar embedding/GeGLU operations appear in the new
`DecodeOutput.gemma_reports`; normalization/projection/rotary report through the
existing registry. Existing scalar compressed and block attention reports retain
their meaning. This field is another documented provisional pre-1.0 API addition.
A uniform sliding-window override rejects Gemma weights. Caches remain fully
budgeted, with staged all-layer commit and cancellation/budget rollback on all
storage backends. The Gemma document lists exact trained checkpoint scope,
unsupported variants and reproduction commands.
