# Tiny Llama Q4/Q8 checkpoint qualification

On 2026-12-04 the owning compressed decoder ran two derived versions of the
[pinned stories260K checkpoint](LLAMA_QUALIFICATION.md). The pinned llama.cpp
quantizer (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`) generated Q4_0 and Q8_0
matrices with `--pure --tensor-type ffn_down=f32`. This explicit mixed format
retains five FFN down projections as FP32 because their input width, 172, does
not contain complete 32-element blocks. Norms are also FP32. These results do
not qualify the quantizer's default F16 fallback or other quantization variants.
The Rust runtime retains compressed matrices and decodes blocks during compute;
only reference evaluation creates expanded FP32 files.

The [machine-readable report](qualification/stories260k-quantized.json) records
artifact hashes, source revisions, executable/shared-library hashes, command
lines, Rust source state, prompts, output IDs, corpus token IDs and metrics.
The source state is recorded as dirty because the evaluation example/script
were added for this measurement. No throughput or optimized dispatch claim is made.
Native x86-64 and ARM CI passed for the preceding compressed implementation
commit `0d9312a`; these real checkpoint measurements ran only on x86-64.

Two reference modes distinguish different activation arithmetic:

| Format | Owned weight payload | Max probability error vs expanded reference | Max error vs native quantized reference | Exact greedy IDs |
|---|---:|---:|---:|---|
| Q4_0 + FP32 down | 356,320 bytes | 1.375e-6 | 0.007705 | All 48 IDs in each reference mode |
| Q8_0 + FP32 down | 474,848 bytes | 1.127e-6 | 0.010642 | All 48 IDs in each reference mode |

For each format, llama.cpp also expands its quantized blocks back to FP32 using
`--allow-requantize ... F32`. Comparing the Rust compressed computation to this
reference tests the same weights with FP32 activations. The predeclared absolute
probability tolerance is `2e-5`; all 512 next-token probabilities are compared
for each of three prompts, and all 16 greedy IDs per prompt must match.

The native quantized llama.cpp path uses different activation arithmetic.
Its probability differences are descriptive measurements without a tolerance
or universal token parity claim. These three prompts happen to match exactly;
that does not establish parity for arbitrary prompts. The Rust execution uses
FP32 activations, FP32 caches and scalar compressed matrix multiplication.

## Small corpus quality measurement

The four [project-authored toy stories](qualification/stories-smoke-corpus.json)
are tokenized by the pinned llama.cpp tokenizer with the checkpoint vocabulary
and special-token insertion enabled. No Rust tokenizer compatibility is claimed.
Teacher-forced logits predict every token after each document's first token:
307 predictions, no cross-document context, context limit 256. Perplexity is
`exp(sum(-log p(target))/predictions)` using stable log-sum-exp on Rust logits.
No sampling or generated-token substitution enters this calculation.

| Format | Perplexity | Ratio to FP32 | Greedy agreement with FP32 | Mean total variation from FP32 |
|---|---:|---:|---:|---:|
| Original FP32 | 4.564077 | 1 | 100% | 0 |
| Q4_0 + FP32 down | 4.939836 | 1.082330 | 81.76% | 0.140949 |
| Q8_0 + FP32 down | 4.552494 | 0.997462 | 99.35% | 0.008156 |

This corpus is small and intentionally simple. Its overlap with model training
is unknown. Q8's slightly lower score is not evidence that quantization improves
general quality. Representative held-out perplexity and downstream task quality
remain open, as do larger checkpoints and broader formats. M4 is not fully
qualified by this smoke measurement. A subsequent
[designated-validation-shard evaluation](HELDOUT_QUALITY.md) now adds 128
deterministically selected stories and 32,439 targets per format, paired document
uncertainty intervals and explicit split/tokenizer-training provenance. It
measures quality on the supported tiny checkpoint; larger-model and downstream
task qualification remain separate.

## Reproduction

Use the source/build pins and original FP32 download in
[LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md), then build the reference
`llama-quantize` target in the same build directory. No model or binary is
checked into this repository.

```sh
cargo build --release -p rci-runtime --example llama-generate --example llama-logits --locked
python3 scripts/qualify_quantized_llama.py \
  --model /tmp/jxai2-models/stories260K.gguf \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --quantizer /tmp/jxai2-llama-cpp-build/bin/llama-quantize \
  --server /tmp/jxai2-llama-cpp-build/bin/llama-server \
  --rust-generate target/release/examples/llama-generate \
  --rust-logits target/release/examples/llama-logits \
  --work-dir /tmp/jxai2-quant-qualification \
  --corpus docs/qualification/stories-smoke-corpus.json \
  --output /tmp/stories260k-quantized.json
RCI_QUANT_STORIES_DIR=/tmp/jxai2-quant-qualification \
  cargo test -p rci-runtime --test quantized_checkpoint --locked -- --ignored
```

The script starts its own loopback reference servers and stops them on success
or failure. It checks the original model hash, clean reference source pin,
running server build, model path and context. Each run regenerates derived
models and records their hashes. The optional Rust regression assumes those
artifacts were verified by the script. `llama-logits` emits teacher-forced logits
for at most 256 token IDs under a fixed 256 MiB decoder payload budget; it is an
evaluation example, not a streaming or performance API.
