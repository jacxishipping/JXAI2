# Scalar causal attention reference

`rci-attention::causal` computes a single-sequence causal attention reference with
FP32 tensor inputs/output and f64 dot products, exponentials, normalization and
weighted-value accumulation. It introduces no external dependency or unsafe code.
This is a numerical oracle; it is not an optimized attention implementation.

Q has shape `[queries,query_heads,key_width]`, K `[keys,kv_heads,key_width]`,
V `[keys,kv_heads,value_width]`, and output `[queries,query_heads,value_width]`.
Both widths and both head counts must be positive. Query heads must be divisible
by KV heads; query head h uses KV head `h / (query_heads/kv_heads)`. Equal head
counts provide MHA, smaller KV head counts provide GQA, and one KV head provides
MQA. Different positive key/value widths are accepted. Existing validated
strided/broadcast input and padded output layouts are supported.

`CausalConfig::new(scale,query_start,key_start,context_length)` requires finite
positive scale and nonzero context length. It stores contiguous absolute query
and key position ranges, checked against context using u32 arithmetic. Both start
positions must be inside context, even for empty ranges. A key is visible when
`key_start+key_index <= query_start+query_index`. Nonempty queries require at
least one visible key for every row. With full causality the first row suffices;
windowed calls also preflight the first later row whose stored keys are too old. Empty query sequences are valid and write nothing.
An explicit `with_sliding_window(window)` requires a positive window and adds
`query_position - key_position < window`, including the current query. The
default remains full causal. Masking does not evict keys or rebase positions.
No dropout, external mask, padding mask, RoPE or KV ownership is implicit. Callers explicitly supply already-rotated Q/K if desired.

The caller supplies `&mut [f64]` scratch. `config.workspace_elements(q_shape,
k_shape,v_shape,out_shape)` validates metadata and returns the required number
of elements: key count for nonempty queries, zero otherwise. Multiply by eight
with checked arithmetic when applying a byte budget. The function allocates no
payload or metadata storage. It uses the scratch prefix for one query/head's
visible scores, replacing them with max-subtracted exponentials, and recomputes
that row for the next head/query. Scratch after the required prefix and output
padding/trailing storage remain untouched. Scratch contents within the prefix
after success are unspecified.

All shapes, positions, scratch length and input values are checked before output
or scratch writes. Every logical Q/K/V value must be finite, including masked old and
future keys and unused K/V in an empty-query call. Invalid values return their
operand/index. Validation errors preserve output and scratch. Fully masked
nonempty requests return NoVisibleKey rather than fabricating a probability row.
The finite-input contract differs from the vector softmax kernel's negative-
infinity mask contract: causality here is represented by positions.

For each visible key, dot products accumulate in increasing channel order in
f64, then multiply by the caller's f32 scale converted to f64. The kernel
subtracts the row maximum before exponentiation, sums in increasing key order,
and accumulates weighted values in f64 before one rounding to f32. This avoids
f32 score overflow for extreme finite values. It uses ordinary arithmetic with
no explicit fused multiply-add. Same-build repeatability is expected; cross-
platform bit identity or model accuracy is not claimed.

```sh
cargo run -p rci-attention --example causal-gqa --locked
cargo test -p rci-attention --locked
```

The example uses uniform scores and two KV heads shared by four query heads.
Its output is `[2,2,10,10, 3,3,15,15, 5,5,20,20]` with 24 bytes of caller scratch.
It has no checkpoint provenance and does not measure model throughput.

Nine integration tests cover 16 head/position combinations at three width
pairs (48 fixtures), compared with separately materialized f64 score/weight
matrices; known causal averages, contiguous GQA head mapping, future-key isolation,
full-prefill/incremental-prefix parity, extreme finite values, strided/broadcast
inputs, padding, malformed shapes/heads/configuration/ranges, empty sequences,
nonfinite values and failure preservation of output/scratch.

The reference also participates in kernel-registry and execution-plan dispatch.
`rci_kernels::CausalConfig` and `AttentionError` re-export its configuration and
errors. `Request::CausalAttention` carries Q/K/V, config, typed mutable f64 scratch
and FP32 output. Preview and run share the same validation through
`rci_attention::validate`, and validation never writes output or scratch.
`KernelError::Attention` retains the typed source error. The registry reports
scalar.f32.causal_attention with FP32 storage and F64 accumulation; it now has
seventeen compiled scalar entries.

`Operator::CausalAttention { config }` takes three preceding FP32 TensorIds in
Q,K,V order. Compilation infers output shape and validates head/position rules.
Each execution allocates one fallibly reserved f64 scratch buffer for the largest
attention node and reuses it serially across nodes. MemoryPlan.workspace_bytes()
reports planned scratch; planned_payload_bytes() includes it, while the logical
tensor payload sum excludes scratch. Actual retained capacity is checked and
charged with inputs/slots, including in pool leases and completed results. Reset,
failure and result drop release scratch. Empty-query nodes require zero scratch.
See RUNTIME_CORE.md for resource exclusions and lifetime rules.

```sh
cargo run -p rci-runtime --example causal-attention --locked
```

This session example produces the same synthetic averages, with 24 planned
scratch bytes and 168 retained total payload bytes, then resets to zero.
Two dispatch tests verify preview preservation, actual execution, error handling,
workspace/precision JSON reports and unused scratch. Seven runtime tests cover
three-operand compilation, exact budget limits, retained scratch pool charges,
failure/reset/recovery, serial workspace reuse, excess input capacity, zero-byte
empty requests and RoPE Q/K nodes feeding attention. Batched decoder wiring,
KV cache ownership remains pending. Batched decoder wiring and a complete
synthetic forward-pass fixture are now described in SYNTHETIC_TRANSFORMER.md.
