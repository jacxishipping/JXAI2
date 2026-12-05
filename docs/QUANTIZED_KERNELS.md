# Q4_0 and Q8_0 scalar references

`rci-quant` provides explicit little-endian GGML Q4_0/Q8_0 descriptors,
validated borrowed and owning compressed matrices, row/embedding decoding and scalar FP32-activation
dot/GEMV/GEMM. The implementation is safe Rust with no dependencies, payload
compute allocations, threads, optional ISA or C++ runtime dependency.

| Format | GGUF ID | Elements/block | Bytes/block | Layout |
|---|---:|---:|---:|---|
| Q4_0 | 2 | 32 | 18 | FP16 scale, 16 packed bytes; low nibbles are first 16 values, high nibbles next 16; subtract 8 |
| Q8_0 | 8 | 32 | 34 | FP16 scale, 32 signed int8 values |

Both multiply integer values by the decoded FP16 scale. Zero, signed zero,
negative, normal and subnormal scales are accepted. Nonfinite scales are rejected
at construction, including in otherwise unused rows. Half conversion preserves
sign and exact finite FP32 representations. Format IDs outside this table fail
explicitly. Rows must contain complete 32-element blocks, without implicit
padding, truncation or per-matrix flattening across row boundaries.

`QuantMatrix::new(format,rows,columns,bytes)` validates dimension arithmetic,
exact compressed byte length and all scales. It borrows immutable bytes in
output-major row order (GGUF dimensions `[columns,rows]`). `decode_row` writes
one full row into caller storage; it never owns decoded matrix storage.
`dot_row` and `gemv` multiply compressed rows by FP32 inputs. `gemm` computes
`output[tokens,rows] = activations[tokens,columns] * weights^T`. Compute decodes
one block at a time into 32 stack FP32 values, so no full-model FP32 expansion
is required by these entry points. Accumulation follows increasing column order
with FP32 multiplication/addition and IEEE propagation. Activation nonfinite
values and arithmetic overflow propagate; they are not silently sanitized.

All argument lengths, row indices and products validate before output writes.
Zero dimensions are explicit: zero reduction produces zero outputs, zero rows
or tokens produce no outputs. Dimensions still determine required activation
length, including zero-output calls. Matrix view ownership does not account for
memory externally retained by callers. `OwnedQuantMatrix::from_vec` takes exclusive
ownership without copying and budgets actual vector capacity, including spare
bytes. It exposes immutable views without rescanning scales. The caller budgets
the original allocation; the constructor does not allocate or expand weights.
`embedding` validates all token IDs and output length before decoding any rows.

A pinned ggml C implementation generated the checked-in block and decoded-byte
fixtures. Differential tests require bit-exact decoded FP32 values, including
signed/subnormal/max-finite scales and packed/signed code ordering. Compute
matches expanded reference fixtures in increasing reduction order. Tests also
cover malformed widths, truncated storage, late invalid scales, unsupported IDs,
overflow arithmetic, invalid output lengths, unchanged output on error and
empty dimensions. The fixtures and hashes are in
[tests/fixtures](../crates/rci-quant/tests/fixtures/provenance.json).

Reproduce using the same pinned llama.cpp source/build as
[LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md):

```sh
python3 scripts/generate_quant_fixtures.py \
  --reference-source /tmp/llama-reference \
  --library /tmp/llama-reference-build/bin/libggml-base.so \
  --output /tmp/quant-fixtures
cargo test -p rci-quant --locked
```

The fixture generator uses Python ctypes solely to call the trusted local
reference library; the Rust crate and its tests do not need Python or C++.
The byte layout follows the pinned
[ggml block structures](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-common.h)
and [dequantizers](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-quants.c).

The GGUF parser validates compressed block ranges. The [Llama loader](LLAMA_GGUF.md)
and [incremental decoder](INCREMENTAL_DECODER.md) retain and execute Q4_0/Q8_0
weights with FP32 activations and caches. Synthetic GGUF tests compare all
compressed projections and embeddings against expanded weights, including tied
output, mixed storage, chunking and reset. Direct compressed scalar operations
are reported separately from the FP32 registry. [Tiny checkpoint comparisons
and toy-corpus perplexity](QUANTIZED_QUALIFICATION.md) are recorded. Optimized
quantized dispatch and broader model/downstream task measurements remain open.
[Held-out tiny-checkpoint quality](HELDOUT_QUALITY.md) now has a pinned
author-designated validation-shard sample, paired degradation measurements and
documented tokenizer-training/sampling limitations.
M4 is not yet fully qualified.

## Post-1.0 opt-in SIMD candidate

`optimized::QuantExecutor` adds typed Q4_0/Q8_0 dot, GEMV and GEMM entry points.
Construction checks AVX2/NEON process usability; `scalar()` forces the existing
reference. BF16 remains scalar. Existing methods and runtime defaults do not
change. Eight lane accumulators change reduction rounding; separate scale and
activation products do not require FMA. Nonfinite/overflow-risk activations use
the scalar reference. `backend(matrix)` reports the preferred backend, not a
promise that exceptional inputs execute native instructions.

All lengths/products validate before output writes. Matrices remain compressed;
32 FP32 product slots plus eight FP32 accumulators are fixed stack payload
(excluding compiler spills/frame overhead). Kernels have no heap or thread
creation. Q4 low/high nibbles and signed Q8 codes widen before scaling; native
loads are unaligned and remain inside complete validated blocks.

Tests cover pinned scale extremes, both forced scalar and native dispatch,
malformed arguments, zero dimensions and nonfinite/overflow-risk activations.
The x86 focused ASan run passed 15 tests. Native ARM execution, trained-checkpoint
quality, tiled GEMM reuse and full performance acceptance are pending. Synthetic
GEMV raw aggregate diagnostics, including the slower rejected ordered reduction,
are retained under `qualification/quantized-simd/`; these do not satisfy the
same-host release performance gate. Reproduce the diagnostic with:

```sh
cargo run --release -p rci-quant --example compare-quantized --locked
```

`gemm_tiled` is a separate experimental entry point reusing each decoded block
across four tokens with lane accumulators. It retains scalar fallback for BF16,
small token counts, unsupported CPUs and exceptional activation tiles; tails use
the untiled implementation. All public input lengths validate before writes.
The retained upper-bound scratch accounting includes 32 decoded FP32 weights,
32 product slots and four sets of eight accumulators, excluding compiler frames.
The revised tile accumulates products in native registers without staging those
product slots. Tests cover 0/1/3/4/5/8/9 tokens, tile tails, zero reduction,
malformed lengths and exceptional activations. The final local ASan run passed
15 tests. Raw initial/revised synthetic tile diagnostics and exact-source hashes
are in `qualification/quantized-simd/tiled/`. Neither diagnostic enables default
selection or establishes native ARM tiled performance.

At commit `1890e75`, native x86 and ARM tests and trained-checkpoint jobs passed;
the Rust workflow failed at Rustdoc because unquoted bracketed shapes were
interpreted as links. This is corrected in the tiled candidate and the full
workspace documentation build passes locally with warnings denied. The earlier
memory-safety, baseline-ISA, API-review and performance workflows passed. These
results do not qualify the later tiled implementation on native ARM.

## Explicit decoder execution policy

`IncrementalDecoder::with_quantized_execution(QuantizedExecution::Simd)` opts
quantized projections into fused native kernels. `TiledSimd` explicitly selects
the experimental four-token tile. All existing constructors retain `Scalar`.
The consuming builder rejects a nonempty decoder, preventing an implicit policy
change within a committed prefix. `quantized_execution()` reports configuration,
not actual per-matrix ISA use: BF16, exceptional inputs and unavailable native
features retain scalar fallback. No retained packing cache or additional worker
threads are introduced. Existing quantized reports continue to describe storage
and operation dimensions; they do not claim a selected native backend.

The exact-checkpoint regression loads each catalogue identity through full-file
verification, compares both opt-in policies against scalar over a prompt of at
least five tokens and three teacher-forced incremental steps, requires equal
greedy IDs and maximum absolute full-vocabulary softmax probability error at
most 2e-5. This is same-weight numerical parity, not a held-out task-quality or
original-weight equivalence claim. Native CI runs it with the existing ignored
trained-checkpoint tests. New decoder policies do not change the historical
checkpoint identity or loading options.
