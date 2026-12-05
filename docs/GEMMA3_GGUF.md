# Gemma 3 text GGUF inference

`rci_runtime::gemma3::load_gemma3` implements the Gemma 3 text decoder over
explicit GGUF tensor mappings. The trained checkpoint below is the **ggml-org
Gemma 3 270M Q8_0 conversion**. This token-ID interface does not imply compatibility
with every Gemma model, its tokenizer, chat templates, vision or task quality.

## Computation and ownership

Gemma's embedding width is independent of its attention width. In the qualified
model, embeddings/residuals are 640-wide while four 256-wide query heads form a
1024-wide projection. KV has one 256-wide head. `DecoderConfig::heads` and
`head_width` continue to describe attention; `DecoderWeights::embedding_width()`
reports the separate residual width. Existing Llama/Qwen/Mistral constructors
retain their original equal-width contract.

The Gemma-specific sequence is:

1. Look up embeddings and multiply by `sqrt(embedding_width)` in FP32.
2. Pre-attention weighted RMSNorm; rectangular Q/K/V projections.
3. Weighted RMSNorm independently within each Q/K head, then split-half RoPE.
4. Causal GQA with score scale `1/sqrt(head_width)`, local/global mask and rotary
   base selected per layer; merge heads and apply rectangular output projection.
5. Post-attention weighted RMSNorm, then residual addition.
6. Pre-FFN weighted RMSNorm; `GELU_tanh(gate) * up`, then down projection.
7. Post-FFN weighted RMSNorm, then residual addition.
8. Final weighted RMSNorm and vocabulary projection.

The tanh GELU is `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))` in FP32,
including the negative-infinity zero limit. This is not SwiGLU. Nonfinite final
logits still reject before cache commit. All RMS vectors contain **already
shifted GGUF multipliers**: the reference converter adds one to the original HF
norm offsets. The runtime must not add one again.

`Gemma3Config` and `Gemma3LayerNorms`, together with
`DecoderWeights::from_gemma3`, expose the corresponding explicit low-level
construction. Main tensor ordering remains embedding, nine per-layer tensors,
final norm and output; four additional F32 norm vectors per layer are supplied
separately. All shapes, finite norm values and actual retained capacities are
validated. `gemma3_config()` returns the immutable policy. Embedding scaling
and GeGLU emit `DecodeOutput::gemma_reports`; head and branch norms use the
existing kernel registry and selection reports.

Immutable weights remain `Arc`-shareable. All reference/online/blocked attention
paths use the same per-layer mask/RoPE policy and transactional staged K/V. Reset,
context bounds, shared slab ownership, cooperative cancellation and conservative
payload admission keep their existing contracts. A uniform
`with_sliding_window` override rejects Gemma weights rather than erasing their
hybrid policy. Neither local attention nor this adapter evicts old cache entries;
all absolute positions and allocated context remain budgeted.

## Metadata and tensor contract

`Gemma3LoadOptions` aliases the provisional dense load options: parser limits,
retained tensor budget and optional positive context limit no greater than the
GGUF-declared context. `LoadedGemma3` and `Gemma3LoadError` alias the dense result/error
surface. `load_gemma3_f32` rejects compressed tensors before payload reads.

The loader requires `general.architecture=gemma3`, embedding/FFN/layer/context
sizes, head counts, positive `attention.key_length`, RMS epsilon, global
`rope.freq_base`, positive `attention.sliding_window` and the vocabulary array.
Values use the `gemma3.` namespace. An explicit value length must equal the key
length. Rotary dimension, if present, must cover the full head; otherwise the
head width is used. Key/value/projection widths are checked with overflow-safe
arithmetic. Non-divisible embedding/query widths are intentional and supported.

The pinned GGUF reference's two defaults are explicit here:

- `gemma3.attention.sliding_window_pattern`: scalar positive interval, default
  **6**. Every sixth layer, counted from one, uses full attention. Other layers
  use the local window. Boolean per-layer arrays are not accepted.
- `gemma3.rope.freq_base_swa`: positive rotary base greater than one, default
  **10000**. Local layers use this base; full layers use the declared global base.

A local window includes the current position. Window 512 means
`0 <= query_position - key_position < 512`; prefix 512 still sees all keys,
whereas prefix 513 excludes the oldest key in local layers. Full layers keep all
causal keys. Configured windows larger than the selected context are valid.

For the qualified file (`i=0..17`), GGUF dimension order is:

| Tensor | GGUF dimensions |
|---|---|
| `token_embd.weight` | `[640,262144]` |
| `blk.i.attn_norm.weight`, `blk.i.ffn_norm.weight` | `[640]` |
| `blk.i.attn_q.weight` | `[640,1024]` |
| `blk.i.attn_k.weight`, `blk.i.attn_v.weight` | `[640,256]` |
| `blk.i.attn_output.weight` | `[1024,640]` |
| `blk.i.attn_q_norm.weight`, `blk.i.attn_k_norm.weight` | `[256]` |
| `blk.i.post_attention_norm.weight`, `blk.i.post_ffw_norm.weight` | `[640]` |
| `blk.i.ffn_gate.weight`, `blk.i.ffn_up.weight` | `[640,2048]` |
| `blk.i.ffn_down.weight` | `[2048,640]` |
| `output_norm.weight` | `[640]` |
| `output.weight`, when supplied | `[640,262144]` |

This file omits output weights: its embedding is copied and transposed/oriented
as appropriate in its retained format for tied logits, with both copies charged.
There are **127 Q8_0 matrices and 109 F32 norm vectors** on disk. The retained
runtime tensor payload including tied output is **463,276,544 bytes**. Q4_0,
Q8_0 and BF16 matrices compute directly with FP32 activations and FP32 increasing
column accumulation; no full-model FP32 expansion occurs in the runtime. F32
matrices use the existing input-major projection orientation.

Unknown Gemma execution metadata, extra/missing tensors, invalid dimensions,
nonfinite vectors, insufficient budget, biases, fused QKV, multimodal tensors,
softcaps, scaled/partial RoPE, unsupported tensor formats and other architecture
names reject explicitly. The pinned reference's **62-layer
Gemma 3 27B** profile uses a different attention scale and is explicitly rejected.
Gemma 1/2/3n/4 and embedding models are not aliases for this decoder. Broader
Gemma 3 checkpoints require their own qualification; synthetic format tests do
not qualify trained Q4_0/BF16 checkpoints.

## Pinned artifacts and independent reference

- Public converted repository: `ggml-org/gemma-3-270m-GGUF`, revision
  `360e988e4c99209d62d171ca1a46aceb4b224791`. Its publisher metadata identifies
  `google/gemma-3-270m` as the base model.
- File `gemma-3-270m-Q8_0.gguf`, **291,543,744 bytes**, SHA256
  `e00cf79514204dfe2f4d6943f277ffea7fd8a4c8e955b4b7a869cfc157694881`.
- 18 layers, embedding 640, query heads 4, KV heads 1, head width 256, FFN 2048,
  vocabulary 262144, GGUF-declared context 32768, RMS epsilon 1e-6, global RoPE base
  1e6, local base 10000, window 512 and full-attention interval 6.
- BOS 2, EOS 1, PAD 0 come from GGUF. The example uses explicit prompt IDs and
  only declared EOS; it does not infer additional end-of-generation IDs.
- Clean pinned llama.cpp revision
  `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, CPU AVX2/FMA build, native tuning,
  OpenMP and GPU off. `conversion/gemma.py` documents norm shifting and
  `src/models/gemma3.cpp` documents layer/norm/embedding/attention conventions.
- Reference-only `llama-quantize --allow-requantize INPUT EXPANDED F32 1`
  produces **1,078,917,824 bytes**, SHA256
  `4ef3d3f482a20033c6f461cf47eb4be0848a3764e2ca985168878a10e3300e83`.
  The runtime never loads this expansion during the Q8 qualification.

`scripts/gemma3_reference.py` maps expanded F32 storage into unmodified
**Transformers 4.57.3 `Gemma3ForCausalLM`** on **PyTorch 2.9.1+cpu**. It checks
all 236 input mappings, leaves Q/K split-half order unchanged, subtracts the
converter's norm shift and uses a tied view for the output. The library supplies
all decoder arithmetic. Nonpersistent rotary and embedding-scale buffers are
initialized on CPU using library classes. Parameters/activations are FP32,
eager attention, one intra/inter-op thread, deterministic algorithms and
full-sequence `use_cache=false`; only the last vocabulary row is projected.

The HF configuration describes the **converted GGUF** and the pinned reference's
local defaults, not the original gated HF checkpoint. Original gated weights and
configuration were not downloaded, so this is same-expanded-weight mathematical
qualification, not parity with an unquantized original or its task scores.

The reference uses five explicit prefixes (lengths 2, 6, 511, 512, 513). The
long sequence repeats the GGUF pieces for a short story, with BOS. For each
prefix it also expands the local mask to full context, preserving the local
rotary base: the control changes only visibility. The control is identical
through length 512 and differs at 513. The qualifier compares **every one of
262144 probabilities**, normalized by stable f64 softmax, with absolute tolerance
**2e-5**. Eight greedy tokens are checked on hello, capital and prefix 513
(24 generated IDs); the first selected ID is checked at 511 and 512. Rust probes
those two prefix rows in its single 513-token causal prefill.

The pinned llama.cpp reference is a secondary full-vocabulary/greedy comparison
with FP32 expanded weights, one CPU thread, context 1024, batch/ubatch 32, FP32
K/V and flash attention off. That build defines `GGML_GELU_FP16`: its GeGLU
rounds through an FP16 lookup table even for F32 matrices. Its numerical results
are labelled separately and are not the FP32 tanh acceptance oracle. Raw HTTP
probability mass and error are retained before full-vocabulary normalization.

The committed report `docs/qualification/gemma3-270m-q8.json` records source,
model, expansion, binary, installed reference/library, script and dependency
hashes; CPU/toolchain/settings; all prompt/reference/generated IDs; full-vector
probability/logit errors and visibility controls. Qualification caches are reused
only for exactly matching descriptors. Historical qualification reports remain
historical; they are not rewritten as evidence for the new runtime source.

## Reproduction and tests

Model files and optional Python reference packages are local, ignored artifacts;
this implementation adds no production Cargo or Python dependency. See
`MISTRAL_GGUF.md` for the optional pinned CPU environment setup using
`scripts/requirements-mistral-reference.txt` (the same reference versions).
After independently obtaining and verifying the pinned model and reference:

```sh
cargo run --release -p rci-runtime --example gemma3-generate -- \
  MODEL.gguf 2,9259 8 1024 2048 reference 32

cargo run --release -p rci-runtime --example gemma3-generate -- \
  MODEL.gguf TOKEN_IDS_CSV 8 1024 2048 blocks16 32 511,512

llama-quantize --allow-requantize MODEL.gguf EXPANDED.gguf F32 1
cargo run -p rci-gguf --example inspect-model -- EXPANDED.gguf > manifest.json

target/qualification-env/bin/python scripts/gemma3_reference.py \
  --model EXPANDED.gguf --manifest manifest.json --output hf.json

cargo build --release -p rci-runtime --example gemma3-generate
python3 scripts/qualify_gemma3.py \
  --model MODEL.gguf --expanded-model EXPANDED.gguf \
  --transformers-reference hf.json --reference-source /path/to/pinned/llama.cpp \
  --server /path/to/pinned/bin/llama-server \
  --quantizer /path/to/pinned/bin/llama-quantize \
  --rust-example target/release/examples/gemma3-generate \
  --work-dir target/gemma3-qualification --output gemma3-report.json

RCI_GEMMA3_MODEL=/path/to/MODEL.gguf \
  cargo test --release -p rci-runtime --test gemma3_checkpoint -- --ignored
```

The default independent f64 full-sequence test uses rectangular projections,
several layers with both local and global attention, distinct rotary bases,
nonidentity per-head/branch norms and GeGLU. It covers all four retained formats,
chunk sizes 1/2/4/9 and reference/online/scattered-block caches. Removing the
window, layer alternation or local rotary base must change the oracle's output.
Preflight guards prove malformed metadata/shapes/types/budgets reject before
payload reads. Constructor tests exercise invalid norm/config/budget cases and
GELU infinity/NaN limits. Cancellation-at-every-boundary and late budget-failure
tests now include Gemma on all cache backends and verify prior caches/leases and
successful retries. The optional trained test checks all three backends, varying
chunks, both short greedy continuations and the shared 511/512/513 boundary.

Native x86-64/ARM64 CI runs default numerical fixtures, not large downloaded
checkpoints. Representative task quality, trained ARM64 model qualification,
performance, additional Gemma families/tokenizers and stable release gates
remain separate work.

Multi-part sets use `load_gemma3_shards`/`load_gemma3_f32_shards`, with the same
hybrid-attention policy and one aggregate weight budget; the shared shard
validation rules are in [LLAMA_GGUF.md](LLAMA_GGUF.md#multi-part-shards).

On the measured worktree, 360 default workspace tests/doctests passed, with seven
optional checkpoint tests excluded by default. All seven optional tests passed
separately, including the new Gemma test in 460.75 seconds and the existing
Llama/Q4/Q8/BF16/SPM/Qwen/Mistral regressions. Formatting, strict all-target Clippy,
warning-denying docs and all-target AArch64 cross-checks passed. The large-model
regression's duration is a test observation, not a controlled performance claim.
