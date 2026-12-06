# Experimental Llama GGUF loading

`rci_runtime::llama::load_llama` reads a little-endian v2/v3 GGUF and
constructs explicit decoder weights. It supports conventional dense Llama
pre-norm RMS/SiLU-SwiGLU blocks with MHA/GQA/MQA, equal full rotary key/value
head widths, no biases and no RoPE scaling. It accepts FP32 normalization weights and FP32/Q4_0/Q8_0/F16/BF16/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K matrices; the K-quant layouts and their synthetic-only evidence are described in [K_QUANTS.md](K_QUANTS.md).
`load_llama_f32` remains a strict FP32-only entry point. The example uses
`load_llama`. F16 matrices are direct two-byte half-precision reads widened
exactly to FP32; F16 normalization vectors and other matrix formats fail
explicitly.
The [executable compatibility registry](COMPATIBILITY_REGISTRY.md) can now
route this strict adapter or verify an exact registered artifact first.
Architecture availability alone never validates a checkpoint.

```sh
cargo run --release -p rci-runtime --example llama-generate --locked -- \
  /path/to/model.gguf 1 16 128 256
```

Arguments are the model path, comma-separated prompt token IDs, maximum generated
tokens, runtime context and total decoder payload budget in MiB. Defaults for the
three numeric options are 16, 128 and 256. An optional final `online` argument
selects [bounded-scratch attention](ONLINE_ATTENTION.md); `reference` is the default.
An optional chunk-size argument after it enables [chunked prefill](CHUNKED_PREFILL.md). The example prints last-prompt logits and greedy
IDs, and stops on the GGUF EOS ID if supplied. It intentionally does not encode
text or interpret vocabulary pieces as decoded text. Token IDs must come from
an independently compatible checkpoint tokenizer. It runs prefill twice to
show both logits and the generation API; it is not a throughput benchmark.

The loader accepts positive U32/U64 dimension metadata, validates head
relationships and bounds layers to 4096. `tokenizer.ggml.tokens` must be a
nonempty string array; optional `llama.vocab_size` must agree. BOS/EOS IDs are
validated, but no IDs are added implicitly. Runtime context may be reduced,
never extended beyond the GGUF-declared context ceiling. That metadata does not
independently prove the actual training length. Frequency base defaults to 10000.
RMS epsilon is required. Full rotary width is required. Only absent or
`reference` tensor layout and absent/`none` scaling with unit factors are
accepted. Unknown `llama.*` metadata fails closed, so new architecture features
cannot silently change execution. Non-Llama architecture identifiers fail.

Tensor mapping, with GGUF contiguous-first dimensions:

| GGUF tensor | GGUF dimensions | Runtime storage |
|---|---|---|
| `token_embd.weight` | `[width,vocab]` | `[vocab,width]`, direct |
| `blk.N.attn_norm.weight`, `blk.N.ffn_norm.weight`, `output_norm.weight` | `[width]` | direct |
| `blk.N.attn_q.weight`, `blk.N.attn_output.weight` | `[width,width]` | transpose to input/output |
| `blk.N.attn_k.weight`, `blk.N.attn_v.weight` | `[width,kv_width]` | transpose to input/output |
| `blk.N.ffn_gate.weight`, `blk.N.ffn_up.weight` | `[width,hidden]` | transpose to input/output |
| `blk.N.ffn_down.weight` | `[hidden,width]` | transpose to input/output |
| `output.weight` | `[width,vocab]` | transpose to input/output |

The table describes FP32 runtime storage. Compressed matrices retain GGUF
output-major rows without transposition or full FP32 expansion. Their input
widths must be multiples of 32. Missing output weights tie to embeddings with an
owned copy counted in the weight budget: FP32 is transposed, compressed blocks
are copied unchanged. Every other missing/unexpected tensor, unsupported scalar
type, bias or frequency-factor tensor fails explicitly. GGUF Q/K are already
permuted during conversion for adjacent rotary pairs; the adapter uses
interleaved RoPE directly, not the synthetic fixture's split-half convention.

The loader parses and checks the complete directory, semantics, all required
shapes/types and aggregate retained-format logical weight bytes before any payload
read. It allocates each output tensor fallibly, counting actual retained
capacities against one weight budget. FP32 reads use a fixed 4 KiB buffer;
compressed reads write directly into final owned byte storage.
Transposition writes directly into final storage without a full tensor staging
copy. Every FP32 value and every compressed FP16 scale must be finite. Parser metadata, mapping metadata and
read buffers are outside the weight budget. `LoadedLlama` owns weights and token
pieces, so the input reader can close after successful load. Keep the input an
immutable file snapshot throughout loading; a shared mutable file is unsupported.
Decoder creation separately admits caches and temporary execution allocations.

Eight loader integration tests check twelve head/width conversion combinations,
tied output, metadata defaults, context overrides, exact budget boundaries,
nonfinite payloads, injected payload I/O failure and rejection before payload reads. These fixtures validate
mapping behavior, including Q4/Q8 embeddings/projections, tied output and mixed
formats against independently expanded GGUF payloads. [Compressed checkpoint
comparisons and toy-corpus perplexity](QUANTIZED_QUALIFICATION.md) are recorded;
representative quality qualification remains open. [FP32 checkpoint/reference evidence](LLAMA_QUALIFICATION.md)
records successful stories260K FP32 qualification.

The mapping follows the primary [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
[Llama tensor graph](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/src/models/llama.cpp)
and [converter Q/K permutation](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/conversion/llama.py).

## BF16 matrix extension

`load_llama` also accepts retained BF16 (GGUF type 30) matrices with F32 norms.
F16 and BF16 normalization vectors remain unsupported. See
[BF16_QUALIFICATION.md](BF16_QUALIFICATION.md) for numerical, memory and checkpoint
evidence, supported combinations and reproduction.

## Original Llama text input

`llama_tokenizer::load_llama_spm` loads the separately qualified original Llama
SPM vocabulary from the same immutable GGUF. `llama-text` demonstrates text input
and exact generated IDs/bytes for the pinned checkpoint. Other tokenizer modes
remain unsupported. See [SPM_TOKENIZER.md](SPM_TOKENIZER.md).

## Shared dense adapter implementation

Qwen2 uses the same bounded storage/preflight implementation through its own
strict entry points. Llama keeps adjacent-pair rotary ordering and its previous
metadata requirements; Qwen2 requires projection biases and split-half ordering.
`load_llama` still rejects qwen2 files. Dense loader error display text is now
architecture-neutral. See [QWEN2_GGUF.md](QWEN2_GGUF.md).

Legacy `llama`-encoded dense Mistral checkpoints with sliding windows use a
separate [explicit Mistral profile](MISTRAL_GGUF.md). Ordinary Llama loading still
rejects sliding-window metadata; it never guesses missing model execution fields.

Gemma 3 text uses a separate [Gemma adapter](GEMMA3_GGUF.md), with rectangular
projections, additional norms, tanh GeGLU and hybrid local/global attention.
Ordinary Llama loading does not reinterpret a `gemma3` file.

## Multi-part shards

A repository split into `-00001-of-0000N` files is loaded with
`load_llama_shards` (retained formats) or `load_llama_f32_shards` (strict F32).
The parts are presented as one model; nothing about the single-file contract is
relaxed.

- Every part is parsed with the same bounded parser. A directory failure is
  reported as `LlamaLoadError::ShardDirectory { index, error }` so the bad part
  is named, and no payload is read from any part.
- A multi-part set must declare `split.count` and `split.no` on every part. The
  count must equal the number of supplied parts (a missing or extra part is
  rejected) and the indices must be a unique contiguous `0..count-1` set
  (duplicate and out-of-range indices are rejected). If `split.tensors.count`
  is present it must agree across parts and equal the merged tensor count, so a
  silently dropped tensor also fails. Structural failures are
  `LlamaLoadError::Shard { index, reason }`.
- Model metadata may live in any part, but a key repeated in two parts must
  agree exactly; disagreements are rejected rather than resolved by picking the
  first occurrence. `split.*` keys are compared by the rules above instead.
- A tensor name may appear in only one part. Each tensor is read from the part
  that declares it, using that part's own resolved file offset, so a shard whose
  offsets point outside its own file still fails the parser's range checks.
- One `max_weight_bytes` budget covers the whole set. The preflight sums the
  merged tensor directory and retained allocations accumulate across parts, so
  a multi-part model whose parts would each fit is still rejected when their
  aggregate exceeds the budget, exactly as the equivalent single file would be.
- After merging, the ordinary validation runs unchanged: expected tensor names
  and shapes, F32 normalization vectors, supported matrix types, tied or explicit
  output weights, and no FP32 expansion of retained matrices.

Qwen2, explicit Mistral SWA and Gemma 3 expose the same multi-part entry points
(`load_qwen2_shards`, `load_mistral_swa_shards`, `load_gemma3_shards`, plus their
`_f32_shards` variants) with their own architecture and policy validation.
Malformed or unsupported shard sets never produce output.

### Complete-file identity verification

`rci_runtime::registry::load_sharded_architecture` verifies exact part identities
before the strict loader sees anything:

```rust
let parts = ShardSetIdentity::new([
    ShardIdentity::new(len0, "<sha256 of part 0>")?,
    ShardIdentity::new(len1, "<sha256 of part 1>")?,
])?;
let model = load_sharded_architecture(&mut readers, ArchitectureId::Llama, &parts, &options)?;
```

Identities are caller-supplied; no multi-part artifact is registered in the
built-in catalogue, so this path never labels a file checkpoint-qualified. The
part count must match the identity list, and every part is then checked in order
for exact length (before and again after hashing) and SHA-256 over exactly that
length using a fixed 8 KiB buffer. The first mismatch fails with the part index
(`ShardCountMismatch`, `ShardLengthMismatch { part, .. }`,
`ShardDigestMismatch { part, .. }`) before any parser or payload read, and each
reader is rewound to offset zero. The caller must keep every backing snapshot
immutable for the whole call; the interface cannot lock the files. Identities must
be 64 lowercase hex characters and lengths positive.

Synthetic two- and three-part sets built from the same tensors reproduce the
single-file logits exactly; missing, duplicate, non-contiguous, conflicting
metadata, duplicated tensor, declared-count mismatch, corrupt-part and
over-budget cases are covered by focused tests in
`crates/rci-runtime/tests/sharded_gguf.rs`, together with verified loads,
wrong-count/length/digest rejection and a flipped payload byte.
