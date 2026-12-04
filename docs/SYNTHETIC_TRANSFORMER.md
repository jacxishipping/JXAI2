# Complete synthetic decoder graph

The `synthetic-transformer` example builds a complete single-sequence decoder
forward pass from explicit synthetic FP32 weights and bounded u32 token IDs:

1. Embedding lookup produces `[tokens,width]`.
2. Each block applies rowwise weighted RMSNorm, Q/K/V GEMM projections, head
   splitting, split-half RoPE, causal MHA/GQA/MQA attention, head merging,
   output projection and a residual addition.
3. A second rowwise RMSNorm feeds gate/up projections, rowwise SwiGLU, a down
   projection and another residual addition.
4. Final rowwise RMSNorm and an untied output GEMM produce `[tokens,vocabulary]`
   logits. The logits are raw scores; no softmax or sampling is implicit.

Each layer has distinct deterministic weights; normalization weights are shared
across tokens within a layer. Projections use explicit `[input_width,output_width]`
weight matrices. The fixture has vocabulary seven, a maximum context of 32,
positive even head width and query heads divisible by KV heads. It caps dimensions
and depth before allocating fixture weights. These are fixture conventions, not
an architecture or checkpoint format. There is no bias, dropout, trained model,
tokenizer adapter, sampling loop, streaming generation or persistent KV cache.

```sh
cargo run -p rci-runtime --example synthetic-transformer --locked
cargo test -p rci-runtime --test transformer --locked
```

The example has two layers, two query heads, one KV head, head width two, hidden
width six and IDs `[1,4,2]`. It executes 41 nodes and returns `[3,7]` logits. The
first row is approximately `[0.13401937,0.37552983,-0.51453114,0.08801670,
0.12826906,0.36977950,-0.52028155]`. It reports 3,184 logical tensor/token bytes,
2,008 planned/retained bytes including 24 scratch bytes, and resets its session
to zero retained payload. These are synthetic correctness/storage diagnostics;
no throughput, model accuracy or checkpoint compatibility is established.

Four scalar helpers extend the built-in registry to seventeen entries:

| Helper | Contract |
| --- | --- |
| AddRows | Equal-shape rank-two addition; no broadcasting |
| RmsNormRows | Rank-two input/output, rank-one weights shared across rows, finite positive epsilon |
| SwiGluRows | Equal-shape rank-two gate/up/output, vector SiLU arithmetic per element |
| Reshape | Contiguous input/output with equal element count; copies logical storage order |

Matrix helpers support the existing validated strided/broadcast inputs and padded
outputs. They validate every rank/shape/parameter before writing, skip empty
axes and allocate no scratch. RMSNorm uses increasing-channel f32 square sums
with the same overflow behavior as the vector reference. Original vector
operators retain their rank-one contracts; they do not silently flatten matrices.

Runtime `SplitHeads { heads,head_width }` explicitly copies `[T,heads*head_width]`
to `[T,heads,head_width]`; `MergeHeads` copies the reverse. Both require positive
head dimensions and checked products and dispatch as scalar.f32.reshape. They
allocate separate FP32 output slots, participate in lifetime/budget accounting,
and never return aliasing views. Reshape preserves scalar bit patterns, including
NaNs and signed zero. The public kernel also supports other contiguous shapes
with the same element count; runtime exposes only the head transformations.

Four kernel tests cover row numerical sweeps against f64, actual selected kernel
IDs, striding, broadcast weights, padding, invalid ranks/shapes/epsilon/layouts,
bit-preserving copying and huge unused empty axes. Five runtime tests compare 48
full graphs across MHA/GQA/MQA, head widths two/four, lengths one/three/seven and
depths one/three against a separate token-oriented f64 interpreter. That oracle
uses no production kernels, dispatch, reshape or memory planner; it independently
computes normalization, projections, RoPE, normalized attention probabilities,
SwiGLU, residuals and logits. Comparisons use `3e-5*(1+abs(expected))` tolerance.

Additional assertions verify token embeddings, output shapes, node counts,
planned versus actual payload, scratch size, causal isolation of future-token
changes, exact prefix-only parity, session/pool parity at one/two/four workers,
invalid-input cleanup/recovery, result-held pool charges, empty sequences and
compile-time rejection of invalid decoder shapes, arities and head products.
The old raw-product feed-forward and pool-scaling fixtures retain their original
semantics and historical benchmark provenance.

This completes the synthetic decoder forward-pass slice. Native ARM execution
of the new work awaits its push/CI. Real checkpoint qualification, GGUF tensor
mapping/tokenizer provenance, supported quantized dtypes, persistent KV state,
generation and performance qualification remain separate work.
