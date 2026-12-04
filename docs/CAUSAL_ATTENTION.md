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
least one visible key for their first position; later contiguous queries then
also have visible keys. Empty query sequences are valid and write nothing.
No dropout, external mask, padding mask, sliding window, RoPE or KV ownership is
implicit. Callers explicitly supply already-rotated Q/K if desired.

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
or scratch writes. Every logical Q/K/V value must be finite, including masked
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

The crate is currently invoked directly. Kernel-registry and execution-plan
integration, bounded runtime scratch accounting, batched decoder wiring, KV cache
ownership and a complete synthetic transformer remain pending. The kernel
registry still lists twelve scalar kernels and does not claim attention dispatch.
