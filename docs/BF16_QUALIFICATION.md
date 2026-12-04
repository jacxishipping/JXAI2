# Retained BF16 Llama matrices

`load_llama` now accepts little-endian GGUF BF16 (type 30) embeddings and
projection matrices, mixed with F32/Q4_0/Q8_0 matrices. Normalization vectors
must be F32; BF16 norms, F16 matrices and unsupported architectures remain
explicit errors. `load_llama_f32` still rejects BF16. This is one M7 compatibility
slice; Qwen, Mistral, Gemma and tokenizer expansion remain open.

BF16 payloads retain two bytes per value, with no full FP32 matrix expansion.
Rows can have any width, including FFN down widths not divisible by 32. Scalar
embedding, dot, GEMV and GEMM widen each value exactly into FP32; activations,
accumulation and KV storage remain FP32. Dot products visit increasing columns
with separate multiply/add operations. No BF16 SIMD or throughput claim is made.
The existing provisional `QuantFormat::BF16`, `OwnedQuantMatrix`,
`DecoderWeight::Quantized` and `quantized_reports` names cover this retained
floating-point format as well as block quantization. BF16 is not itself a
quantization block format. The enum/error additions extend the provisional API.

Matrix construction rejects every nonfinite BF16 weight before exposing a
validated immutable matrix. The public `bf16_to_f32` conversion itself preserves
all IEEE encodings, including signed zeros, infinities and NaN payloads. Byte
lengths, overflow, capacity budgets and every embedding token are checked before
compute writes. Tied output storage is currently copied and charged twice.
Shared decoder weights continue to share the retained bytes through `Arc`.

## Numeric and decoder evidence

The checked-in [fixture provenance](../crates/rci-quant/tests/fixtures/provenance.json)
records the pinned llama.cpp revision
`59b716523f1ba73be12a9f0f51eb4c072b7fa523` and shared-library hash. The generator
calls its `ggml_bf16_to_fp32_row` C function on all 65,536 encodings. It captures
raw C output memory so Python float conversion cannot quiet signaling NaNs.
All widened output bits match, including all NaN payloads; 65,280 finite
encodings are accepted as matrix weights and all 256 nonfinite encodings reject.
Other tests cover odd widths, signed/subnormal values, zero reductions, repeated
embeddings, late invalid IDs, malformed lengths, overflow and spare capacity.

Synthetic GGUF tests cover two layers, GQA, odd FFN width 11, mixed F32/BF16,
tied/untied output, exact retained budgets and preflight rejection. The common
retained decoder tests additionally exercise BF16 chunked inference, rollback,
reset, contiguous/block KV backends and shared weight ownership.

## Real checkpoint measurement

On 2026-12-04 the pinned quantizer derived BF16 from the original
[stories260K checkpoint](LLAMA_QUALIFICATION.md) with `--pure ... BF16 1`.
Unlike Q4/Q8, no F32 FFN-down override is needed; normalization vectors remain
F32. The [raw report](qualification/stories260k-bf16.json) retains model/binary
hashes, source fingerprint, reference commands, all output IDs, tokenized corpus
and probability/quality metrics. These real checkpoint runs used local x86-64.
No model weights or reference executables are checked in.

| Measure | Observed result |
|---|---:|
| Retained BF16 + F32 norm weight payload | 587,008 bytes |
| Original F32 weight payload | 1,171,200 bytes |
| Largest probability error versus F32-expanded reference | 6.301e-7 |
| Largest probability error versus native BF16 reference | 9.717e-4 |
| Greedy tokens matched in each reference mode | 48 / 48 |
| Toy corpus predictions | 307 |
| BF16 perplexity / original F32 perplexity | 4.559832 / 4.564077 |
| Perplexity ratio to F32 | 0.999070 |
| Teacher-forced greedy agreement with F32 | 99.02% |
| Mean total variation from F32 | 0.003047 |

The F32-expanded reference holds the stored weights fixed and uses FP32
activations. All 512 next-token probabilities per prompt must differ by at most
`2e-5`, and all three 16-token continuations must match. Native reference BF16
matrix products also convert activations to BF16 (`ggml-cpu.c` type traits), so
that comparison is descriptive, without a probability threshold or universal
greedy parity claim. Runtime caches and activations remain FP32.

The four project-authored toy documents have unknown training overlap. A
slightly lower perplexity is not evidence of a general quality improvement.
These samples do not qualify representative held-out quality, other checkpoints,
other architectures, tokenizer compatibility or the complete M7/M8 matrix.

## Reproduction

Use the pinned source/build/model in [LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md).

```sh
python3 scripts/generate_quant_fixtures.py \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --library /tmp/jxai2-llama-cpp-build/bin/libggml-base.so \
  --output crates/rci-quant/tests/fixtures
cargo build --release -p rci-runtime --example llama-generate --example llama-logits --locked
python3 scripts/qualify_quantized_llama.py --formats BF16 \
  --model /tmp/jxai2-models/stories260K.gguf \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --quantizer /tmp/jxai2-llama-cpp-build/bin/llama-quantize \
  --server /tmp/jxai2-llama-cpp-build/bin/llama-server \
  --rust-generate target/release/examples/llama-generate \
  --rust-logits target/release/examples/llama-logits \
  --work-dir /tmp/jxai2-bf16-qualification \
  --corpus docs/qualification/stories-smoke-corpus.json \
  --output /tmp/stories260k-bf16.json
RCI_BF16_STORIES=/tmp/jxai2-bf16-qualification/stories260K-BF16.gguf \
  cargo test -p rci-runtime --test bf16_checkpoint --locked -- --ignored
```

The optional checkpoint regression assumes artifacts verified by the script and
checks reference IDs across 1/2/16-token prefill chunks, reference/online/block
attention and shared retained weights. Native CI runs the exhaustive fixtures
and synthetic decoder coverage without requiring model downloads.
