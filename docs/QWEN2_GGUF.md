# Dense Qwen2 GGUF token-ID inference

`rci_runtime::qwen2::load_qwen2` loads the dense `qwen2` architecture used by the
explicitly qualified Qwen2.5-0.5B checkpoint below. The incremental decoder now
supports finite F32 Q/K/V biases before rotary attention and an optional F32
output bias. This is a compatibility/numerical qualification slice, not complete
Qwen-family, tokenizer, instruction-quality or performance qualification.

## Mapping and supported combinations

The adapter requires `general.architecture="qwen2"` and conventional dense
RMSNorm, separate Q/K/V projections, GQA/MHA, causal attention, SiLU/SwiGLU and
residual blocks. Embeddings and projection matrices may be F32, Q4_0, Q8_0, F16,
BF16 or a K-quant format (Q2_K–Q6_K, synthetic evidence only; see
[K_QUANTS.md](K_QUANTS.md)); norms and biases must be F32. Biases are required for all Q/K/V projections
in every layer. Fused QKV, partial rotary heads, RoPE scaling/context extension,
sliding-window execution, MoE, multimodal and other architecture identifiers
(including qwen3) reject explicitly. Unknown `qwen2.*` execution metadata and
extra/missing tensors also reject before payload reads where possible.

The tensor layout is:

| GGUF tensor | Logical role |
|---|---|
| `token_embd.weight` | `[vocabulary,width]` embeddings |
| `blk.i.attn_norm.weight` | F32 attention RMSNorm |
| `blk.i.attn_q/k/v.weight` | Separate Q/K/V matrices |
| `blk.i.attn_q/k/v.bias` | F32 vectors of width/kv-width/kv-width |
| `blk.i.attn_output.weight` | Attention output projection |
| `blk.i.ffn_norm.weight` | F32 FFN RMSNorm |
| `blk.i.ffn_gate/up/down.weight` | SwiGLU FFN matrices |
| `output_norm.weight` | F32 final RMSNorm |
| `output.weight` | Output matrix, or retained embedding copy if absent |
| `output.bias` | Optional F32 vocabulary vector |

GGUF projection matrices have output-major rows; the F32 loader transposes into
its existing `[input,output]` convention. Retained matrices stay output-major.
Qwen Q/K values use **split-half** rotary pairs, unlike the adjacent-pair Llama
GGUF adapter. Bias addition precedes Q/K reshape and RoPE. If
`qwen2.rope.dimension_count` is absent, the adapter infers the full head width;
if supplied it must equal that width. This does not weaken Llama's metadata
requirements. Unscaled full-head RoPE and a context no larger than the trained
context are supported. Metadata explicitly overrides the frequency base.

`Qwen2LoadOptions`, `Qwen2LoadError` and `LoadedQwen2` currently alias the shared
provisional dense-loader types. `load_qwen2_f32` additionally rejects non-F32
matrices. Llama entry points continue to reject a Qwen architecture and Qwen
entry points reject Llama. Error display text is now architecture-neutral.

## Biased decoder ownership and accounting

Existing DecoderConfig fields and main tensor ordering remain unchanged.
`DecoderWeights::from_mixed_with_biases` accepts the usual main tensors, either
an empty bias list or one `[Q,K,V]` F32 triple per layer, and an optional output
bias. Shapes and finiteness validate before the immutable model is exposed.
InvalidWeights indices identify main tensors first, layer triples next, then
output bias. Actual vector capacities count against retained weight payload,
including spare capacity. Collection/allocator metadata is outside this budget.
Shared `Arc<DecoderWeights>` includes the same immutable bias allocations.

Bias application updates projection/output temporaries in place with separate
scalar F32 addition; it does not allocate tiled bias matrices. New `bias_reports`
identify operation, token count and width outside the optimized kernel registry.
Existing constructors remain bias-free and their bias reports are empty. The
new constructor/types and DecodeOutput field extend the provisional API.
Cancellation checks precede each bias application, and nonfinite final logits
still reject before every layer's cache commit. No bias SIMD performance claim
is made.

## Explicitly qualified checkpoint

The input is the official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` repository at revision
`9217f5db79a29953eb74d5343926648285ec7e67`, file
`qwen2.5-0.5b-instruct-q8_0.gguf`:

- File bytes: **675,710,816**.
- SHA256: `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`.
- 24 layers, width 896, 14 query heads, 2 KV heads, head width 64, FFN width
  4,864 and vocabulary 151,936; GGUF-declared context 32,768, evaluation context 256.
- 170 Q8_0 matrices and 121 F32 vectors (49 norms and 72 attention biases).
- Runtime retained weight payload: **669,763,072 bytes**. Returned vocabulary
  pieces/parser metadata are outside the weight/decoder payload number.

No weights are checked in. The reference-only F32 expansion was produced by
pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523` with
`llama-quantize --allow-requantize ... F32 1`. Its file is 2,526,617,440 bytes,
SHA256 `7ca334b3cd2cd2a7ed120668d5b4ce9114e927a234806d486ba7db253b092210`,
with 2,520,669,696 bytes of tensor payload. Rust inference retains Q8_0 instead
of expanding those matrices. Other matrix formats have synthetic biased-decoder
tests; no other trained Qwen checkpoint/format is qualified here.

## Reference comparison and normalization

The [machine-readable report](qualification/qwen2.5-0.5b-q8.json) records hashes,
source fingerprint, compiler/CPU, reference commands/profiles, all prompt/output
IDs, raw probability mass and errors. Three raw text prompts are tokenized by
the pinned reference only: `Hello`, `The capital of France is`, and `2 + 2 =`.
The Rust path receives matching token IDs; it does not apply a chat template.
Each prompt generates eight tokens, with **all 24 IDs matching the F32-expanded
reference**. Every prefill comparison requires all 151,936 vocabulary entries
and maximum normalized probability error at most **2e-5**. Observed maximum is
**5.383e-6**. These real-model runs used local x86-64.

The reference HTTP helper's `get_token_probabilities` sorts and cumulatively
sums probabilities in float32. With this large vocabulary, its returned masses
are approximately 1.000769, 1.000362 and 1.000255. Comparing these unnormalized
values directly to a double-precision-normalized distribution would introduce
a systematic error unrelated to model mapping. The qualifier therefore
renormalizes the **entire** returned reference vector using double precision,
as it does for the Rust logits, without omitting any vocabulary entries or
changing the 2e-5 tolerance. Original masses and unnormalized errors are retained
for audit. This method differs from the earlier tiny-vocabulary smoke reports;
those historical reports are preserved.

Native Q8_0 llama.cpp uses quantized activations while Rust uses F32 activations.
That separate comparison is descriptive: normalized probability error reaches
0.034389, and the `Hello` continuation diverges after its first three tokens.
The other two native eight-token continuations match. No native-Q8 universal
probability/token parity or quality-equivalence claim is made. The matched
F32-expanded comparison isolates the same retained weights with F32 activations.

## Correctness coverage and remaining limits

Default tests compare nonzero Q/K/V/output biases against an independent
full-sequence execution graph using materialized broadcast inputs and AddRows.
They cover all four retained formats, full/single/mixed chunks, contiguous/block
caches, tied BF16 output, strict F32 loading, missing/misshaped/nonfinite vectors,
unsupported metadata and actual capacity budgets. Output-bias overflow rejects
staged cache writes. Existing cancellation-at-every-boundary tests now also run
with biases and verify every cache snapshot, pool lease and retry.

An optional release-profile trained checkpoint regression repeats all three
reference continuations with 1/4-token prefill chunks and contiguous/block
caches, sharing retained model weights. Native CI runs the checked-in synthetic
coverage on x86-64/ARM64; this is not a native ARM run of the large checkpoint.

The separately qualified [Qwen2 byte BPE tokenizer](QWEN2_TOKENIZER.md) now adds
bounded raw text input, user-defined partitioning and explicit control parsing.
Chat templates, additional end-of-generation sets, sampling, representative quality/perplexity,
other Qwen variants/checkpoints and model throughput qualification remain open.
The demonstration uses the single GGUF EOS ID. No additional stop IDs are
inferred. The supported baseline has no stop token within its measured eight
outputs. Keep GGUF files immutable while loading and deriving token IDs.

## Reproduction

Use the pinned source/build in [LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md).
Store large models under the ignored target directory, rather than a small tmpfs.

```sh
mkdir -p target/qualification-models
curl -L --fail \
  'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf' \
  -o target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf
sha256sum target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf
/tmp/jxai2-llama-cpp-build/bin/llama-quantize --allow-requantize \
  target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf \
  target/qualification-models/qwen2.5-0.5b-instruct-expanded-f32.gguf F32 1
cargo build --release -p rci-runtime --example qwen2-generate --locked
cargo run --release -p rci-runtime --example qwen2-generate --locked -- \
  target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf 9707 8 256 2048
python3 scripts/qualify_qwen2.py \
  --model target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf \
  --expanded-model target/qualification-models/qwen2.5-0.5b-instruct-expanded-f32.gguf \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --server /tmp/jxai2-llama-cpp-build/bin/llama-server \
  --rust-example target/release/examples/qwen2-generate \
  --work-dir target/qualification-models/qwen2-qualification \
  --output /tmp/qwen2.5-0.5b-q8.json
RCI_QWEN2_MODEL="$(pwd)/target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf" \
  cargo test --release -p rci-runtime --test qwen2_checkpoint --locked -- --ignored
```

Run the test with an absolute model path if Cargo's test working directory differs.
The qualifier enforces both model hashes and reference pin, uses single-threaded
CPU reference execution with F32 KV, batch/ubatch eight and no flash attention,
and terminates its loopback servers on success/failure. Large-model startup has
an explicit 180-second limit; existing tiny-model helper defaults remain 30.
Multi-part Qwen2 sets use `load_qwen2_shards`/`load_qwen2_f32_shards`. The shard
rules, per-part error reporting and one aggregate weight budget are shared with
the Llama adapter, and are documented in
[LLAMA_GGUF.md](LLAMA_GGUF.md#multi-part-shards).

Cached measurements require exact model, executable/library, helper and request
descriptors. The Rust example defaults to a 2 GiB decoder payload budget and
context 128; qualification selects 256. This budget is not whole-process RAM,
and the reference expansion requires additional disk/RAM. The optional large
regression uses release mode to keep scalar Q8_0 evaluation practical.
