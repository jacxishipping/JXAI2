# Tiled online causal attention

`rci_attention::online` computes causal MHA/GQA with FP32 input/output and f64
score, softmax and value arithmetic. It processes up to 32 keys per tile,
rescales the accumulated denominator and weighted value sum when the running
maximum changes, and writes each final value once. Working storage is
`value_width + min(key_tokens,32)` f64 elements, independent of query/head count
and bounded as context grows. Empty queries require no scratch. No full score
row or attention matrix is materialized. The existing `causal` implementation
remains the independent full-row reference and is the decoder default.

The API supports validated contiguous, strided and broadcast input views and
nonoverlapping strided outputs. Shapes, grouped head relationships, absolute
positions, scratch capacity and every input value validate before output or
scratch writes, including causally masked future values. Scratch beyond the
required prefix is preserved. No allocation, unsafe code or threading occurs
in the attention entry point. Contiguous input slices avoid repeated metadata
index checks after validation; other layouts use checked view access.

`online::workspace_elements` validates shapes/positions and computes the scratch
requirement. `online::validate` additionally checks scratch and all payloads.
`online::causal` performs execution. FP64 rescaling changes reduction order,
so comparison with the full-row oracle uses `2e-6 * (1 + abs(reference))` for
FP32 outputs; bit equality for arbitrary inputs is not promised. Extreme finite
FP32 inputs use FP64 dot products to avoid FP32 score overflow.

## Registry and incremental decoding

`Request::OnlineAttention` and `Operation::OnlineAttention` explicitly select
`scalar.f32.online_attention`. The selection report records FP32 storage, FP64
accumulation, actual required scratch and the six attention dimensions. The
registry now contains eighteen scalar descriptors plus seven optional native
SIMD descriptors. The online algorithm currently uses scalar compute on both
architectures. It does not claim AVX2/NEON acceleration.

Opt into bounded-scratch incremental execution with
`IncrementalDecoder::new_with_attention(weights,budget,AttentionBackend::Online)`.
`IncrementalDecoder::new` uses `AttentionBackend::Reference`. All caches, staged
append semantics and decoder temporary accounting apply to both backends. Online
scratch can exceed reference scratch for short contexts; no automatic crossover
selection is implemented. Full-sequence graph plans still use their reference
attention operation. Prefix K/V copies and other temporary materializations
remain; this slice does not implement a KV block allocator or cache-direct
attention.

```sh
cargo run --release -p rci-runtime --example llama-generate --locked -- \
  /path/to/supported.gguf 1 16 256 256 online
```

The final optional argument is `reference` or `online`. All previous example
arguments retain their meaning. Tests cover 324 combinations of heads,
context/tile boundaries, query offsets, query lengths and unequal key/value
widths against the reference, plus late tile maxima, extreme magnitudes,
strides, padding preservation, nonfinite future values and empty requests.
Incremental tests compare 97-token full/chunked/tokenwise execution and verify
bounded scratch reports. Optional trained-checkpoint tests run both backends
for the pinned FP32, Q4_0 and Q8_0 models and their recorded greedy sequences.
These optional model tests require local artifacts; native CI does not download them.

## Measured scope

The [raw x86-64 report](qualification/online-attention-x86_64.json) contains
hardware, compiler/build/source hash, input hashes, selection reports, checksums
and all samples. It compares identical deterministic inputs through the scalar
registry, with three warmups and twenty measurements per backend in alternating
order. The timer includes output-view construction, validation, dispatch,
selection-report allocation and result observation. Payload allocation,
initialization, warmup, verification and serialization are outside timing.

Measured on AMD EPYC:

| Q,K,H,G,D,E | Reference median ns | Online median ns | Reference / online | Scratch bytes, reference → online |
|---|---:|---:|---:|---:|
| 32,32,8,4,8,8 | 292,665 | 122,404 | 2.39× | 256 → 320 |
| 128,128,8,4,8,8 | 4,252,765 | 1,608,535 | 2.64× | 1024 → 320 |
| 64,512,8,2,32,32 | 58,417,231 | 16,444,795 | 3.55× | 4096 → 512 |
| 1,2048,8,1,32,32 | 4,425,205 | 1,665,940 | 2.66× | 16384 → 512 |
| 1,16,8,4,8,8 | 13,829 | 8,664 | 1.60× | 128 → 192 |

This is a checked attention microbenchmark against this project's initial
full-row scalar implementation. It measures neither model throughput nor
llama.cpp performance. Short-context scratch may grow despite reduced latency.
The report supports only its named CPU/workloads; native ARM performance,
thread scaling and broader real-model/context comparisons remain open. Tiny
checkpoint prefill comparisons are linked below. M5 is not fully qualified.

```sh
cargo run --release -p rci-bench --example compare-attention --locked \
  > /tmp/online-attention.json
cargo test -p rci-attention --locked
cargo test -p rci-runtime --test incremental_decoder --locked
```

[Chunked prefill measurements](CHUNKED_PREFILL.md) now include the tiny pinned
FP32 checkpoint and a scoped comparison with optimized llama.cpp. Broader
model/context performance qualification remains open.

## Explicit sliding masks

Both kernels now honor `CausalConfig::with_sliding_window(window)` with absolute
positions and the current query included. The default remains full causality.
Workspace bounds and finite validation of all entries remain unchanged; masked
old K/V is retained, not evicted. See [MISTRAL_GGUF.md](MISTRAL_GGUF.md) for the
trained boundary checks, no-visible-key contract and independent references.
