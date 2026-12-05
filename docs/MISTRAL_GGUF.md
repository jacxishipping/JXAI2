# Explicit dense Mistral sliding-window GGUF inference

`rci_runtime::mistral::load_mistral_swa` loads a conventional dense Mistral
profile represented with legacy `general.architecture=llama` GGUF tensor names.
It executes standard sliding causal attention on every layer, with the query
included in the window. The trained checkpoint qualified here is the pinned
community conversion of **Locutusque/TinyMistral-248M** below. This is a token-ID
interface, not a general Mistral-family or tokenizer/chat compatibility claim.

## Execution contract

`MistralLoadOptions` deliberately has no default. Callers supply:

- `dense: LlamaLoadOptions` for GGUF parser limits, retained weight budget and
  optional bounded context, with the existing dense storage/preflight rules.
- `sliding_window: u32` from authoritative model configuration; zero rejects.
  If GGUF metadata declares `llama.attention.sliding_window`, its positive value
  must match. An omitted field is permitted only because the caller still
  explicitly declares the window. The loader never guesses a window or family
  from a filename, parameter count or vocabulary.

The original pinned model's `config.json` declares **sliding_window=32**. The
pinned older converted GGUF omits this execution-critical field. Its bytes and
tensor payloads remain unchanged; the qualification passes 32 explicitly from
that configuration. Loading this file as ordinary full-causal Llama would be a
different computation after the 32-position boundary. The explicit entry point
makes this distinction reviewable. Ordinary Llama and Qwen loaders continue to
reject sliding-window execution metadata instead of silently reinterpreting it.

The supported baseline uses F32 norms, embeddings, Q/K/V/O projections, full-head
unscaled RoPE, GQA/MHA, pre-norm residuals, SwiGLU and output logits. F32,
Q4_0/Q8_0, F16 and BF16 matrices use the same retained layouts as the Llama adapter;
only **Q8_0** is trained-checkpoint-qualified here. Converted Q/K rows use
adjacent rotary pairs; the reference adapter explicitly undoes that storage
permutation for Transformers' split-half rotary implementation. Tied output
weights retain the established copy-and-charge behavior.

The qualified checkpoint has these GGUF dimension orders (`i=0..11`):

| Tensor name | GGUF dimensions |
|---|---|
| `token_embd.weight` | `[1024,32005]` |
| `blk.i.attn_norm.weight`, `blk.i.ffn_norm.weight` | `[1024]` |
| `blk.i.attn_q.weight`, `blk.i.attn_output.weight` | `[1024,1024]` |
| `blk.i.attn_k.weight`, `blk.i.attn_v.weight` | `[1024,256]` |
| `blk.i.ffn_gate.weight`, `blk.i.ffn_up.weight` | `[1024,4096]` |
| `blk.i.ffn_down.weight` | `[4096,1024]` |
| `output_norm.weight` | `[1024]` |
| `output.weight` | `[1024,32005]` (present in the qualified file) |

Unknown execution metadata, conflicting/invalid windows, unexpected/missing
weights, unsupported tensor types, QKV/MLP biases, fused projections, mixed layer
window patterns, MoE and scaled/partial rotary configurations reject. Mistral3,
Mistral4, multimodal and other separately encoded architectures are unsupported.
All names/shapes/types/logical budgets are preflighted before payload reads;
actual owned capacities are rechecked while loading. Files must stay immutable.

`LoadedMistral` and `MistralLoadError` alias the provisional dense result/error
surface. `load_mistral_swa_f32` restricts input tensors to F32. No production
external dependency or unsafe code is added by this slice.

## Sliding masking and cache ownership

`CausalConfig::new(...)` retains its full-causal default.
`config.with_sliding_window(window)` adds the rule:

```text
key_position <= query_position
query_position - key_position < window
```

Thus window 1 sees only a key at the query position, and window 32 permits 32
positions including the query. Windows larger than context are valid and reduce
to full causality over the available range. Absolute query/key origins remain
explicit. A nonempty query row with no eligible stored key returns
`NoVisibleKey { query }`; the first such row is found during preflight, before
any output/scratch writes. All logical Q/K/V entries, including masked old and
future entries, must still be finite. Empty queries retain their validation and
no-write behavior. Position arithmetic uses widened checked-range calculations.

Both full-row and tiled online kernels use the same validated visibility range.
Full-row scratch still reserves one element per stored key; online scratch stays
`value_width + min(stored_keys, 32)` f64s. Masking does not increase workspace and
does not materialize an attention matrix. Neither interface promises reduced
scratch/cache allocation merely because a window is small.

`KvCache::attend_with_config`, `BlockKvCache::attend_with_config` and
`attend_staged_with_config` accept an explicit causal/windowed configuration.
The key origin and context must match the cache. Existing convenience methods
remain full causal. Block reads traverse committed scattered blocks plus staged
K/V directly. `DecoderWeights::with_sliding_window` attaches the immutable
positive policy to shared model ownership; `sliding_window()` exposes it.
Reference/online/block decoder paths use that policy for every layer/query.

**Masking does not evict, slide storage, rebase positions, or extend context.**
All cached K/V remains committed and budgeted until reset/drop. Per-layer staging,
all-layer validation and atomic commit/cancellation boundaries remain unchanged.
This is not a ring-buffer cache or memory-saving eviction implementation.

## Exact checkpoint and independent references

Converted input:

- Repository `afrideva/TinyMistral-248M-GGUF`, revision
  `0f29010c4bb4fb72d9df79e7b3212b3987cbd84d`.
- File `tinymistral-248m.q8_0.gguf`, **265,261,344 bytes**, SHA256
  `dc363a8e84cd930b4ab25265ae147a2b9724381fc51d055fa05366565275ebd0`.
- 12 layers, width 1024, 32 query heads, 8 KV heads, head width 32, FFN 4096,
  vocabulary 32,005, GGUF-declared context 32,768, RMS epsilon 1e-6, rotary base 10,000.
- 86 Q8_0 matrices and 25 F32 normalization vectors; retained tensor payload
  **263,600,768 bytes**. Runtime activations and increasing-column matrix
  accumulation remain F32; no full-model F32 expansion occurs in Rust.

Authoritative family/window configuration comes from
`Locutusque/TinyMistral-248M` at revision
`e84fb52945d42de4f2361b6047decdc65426dc2b`; `config.json` SHA256
`3bbc66fb7d263fbadfaabc67330ce09116b286e05b43fafcf4dfdeb12779ce65`.
This identifies a trained, scaled-down Mistral model. No unquantized-original
weight parity, instruction quality or published task-score reproduction is claimed.
The source tokenizer/generation configurations and the converted file differ
in their declared BOS/EOS IDs; inference uses explicit validated prompt IDs,
and generation uses the converted file's declared EOS 32001. No complete EOG
set or text tokenizer is inferred.

The reference-only expansion uses clean pinned llama.cpp revision
`59b716523f1ba73be12a9f0f51eb4c072b7fa523`:

- Expanded F32 GGUF: **993,756,832 bytes**, SHA256
  `c0602088024101da5adb25aa8dba05309131fcaf9da1d34b14c381bfaa9b5268`.
- `scripts/mistral_reference.py` maps its tensor storage into **CPU PyTorch
  2.9.1+cpu / Transformers 4.57.3 MistralForCausalLM**, eager attention, F32 weights
  and activations, one intra/inter-op thread, evaluation/inference mode and
  deterministic algorithms. It runs full sequences with `use_cache=false`.
  Decoder math, rotary generation, masking, normalization and FFN come from
  Transformers, not a second custom implementation of the Rust decoder.
- Q/K storage conversion is explicitly inverted; every expected state-dictionary
  name/shape must match strictly. Nonpersistent rotary buffers are initialized
  by the library's own CPU constructor after meta-device ownership setup.
- All model tensors in the reference come from the **same Q8_0 weights expanded
  to F32**, isolating runtime arithmetic from quantization-quality differences.
  Installed model/masking/rotary source files and computational shared libraries,
  exact dependency versions, input/config/tokenizer/manifest/script hashes and
  build settings are retained with the measurements.

The pinned llama.cpp legacy Llama mapping does **not** apply this omitted Mistral
window. It is a separately labelled **full-causal control**, not the sliding-window
oracle. Its full-vocabulary outputs are compared with Transformers with windowing
explicitly disabled. Rust is also run with a full-context window as the same
negative control. Beyond-boundary windowed outputs must differ measurably from
full-causal outputs. This prevents a no-op mask from passing through agreement
between two accidentally unwindowed executions.

[Raw qualification report](qualification/tinymistral-248m-q8.json) records all
five prompt lengths **4, 31, 32, 33 and 65**, each with eight expected generated
IDs. It checks all **32,005** next-token probabilities per prompt with the fixed
absolute tolerance **2e-5**, using stable full-distribution f64 normalization.
CPP exp(logprob) vectors are normalized by their full returned mass; original
mass/errors remain recorded. No vocabulary entries are excluded. The observed maximum windowed probability
error is **2.887e-6**, and all **40** greedy IDs match. The 33/65-token prompts
have windowed/full probability differences of **0.002223 / 0.541912**, while
prefixes through 32 are identical. No production
throughput or task-quality claim is based on this correctness run.

## Tests and remaining scope

Default tests cover independently materialized masks across MHA/GQA/MQA, absolute
origins, window/tile boundaries, unavailable-key rows, masked old/future values,
finite validation and untouched output/scratch. Scattered-block/staged reads
match contiguous/full-row oracles without committing or evicting staged data.
Synthetic full-sequence graph comparisons cover all four retained formats,
windows 1/3/17/64, 1/4/17-token chunks and reference/online/block decoder backends.
Metadata guards check invalid/zero/conflicting windows and unsupported features
before payload reads. Tied compressed output and F32-only rejection are tested.
Cancellation-at-every-boundary tests now include windows 1/2 as well as full
causality, with biased/unbiased models and both cache layouts, checking rollback,
lease counts, snapshots and retry.

The optional trained release regression repeats all five continuations with
single-token reference chunks, nine-token online chunks, and nine-token chunks
in three-token KV blocks. It shares retained weights and resets sequence state
between cases. Native CI runs the checked-in synthetic coverage on x86-64/ARM64;
the trained inference qualification is local x86-64, not native ARM evidence.

Still open: other Mistral checkpoints/variants, tokenizer/chat compatibility,
complete EOG/sampling behavior, eviction, representative quality/perplexity,
model performance and broader milestone/release acceptance. See ROADMAP.md.

## Reproduction

Use the pinned clean reference build documented in
[LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md). Keep large artifacts in ignored
`target/qualification-models`, outside small `/tmp` tmpfs storage. The scripts
consume local artifacts; they do not download or install anything.

```sh
mkdir -p target/qualification-models/tinymistral
curl -L --fail \
  'https://huggingface.co/afrideva/TinyMistral-248M-GGUF/resolve/0f29010c4bb4fb72d9df79e7b3212b3987cbd84d/tinymistral-248m.q8_0.gguf' \
  -o target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf
curl -L --fail \
  'https://huggingface.co/Locutusque/TinyMistral-248M/resolve/e84fb52945d42de4f2361b6047decdc65426dc2b/config.json' \
  -o target/qualification-models/tinymistral/config.json
curl -L --fail \
  'https://huggingface.co/Locutusque/TinyMistral-248M/resolve/e84fb52945d42de4f2361b6047decdc65426dc2b/tokenizer.json' \
  -o target/qualification-models/tinymistral/tokenizer.json
/tmp/jxai2-llama-cpp-build/bin/llama-quantize --allow-requantize \
  target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf \
  target/qualification-models/tinymistral/tinymistral-248m.expanded-f32.gguf F32 1
cargo run --release -p rci-gguf --example inspect-model --locked -- \
  target/qualification-models/tinymistral/tinymistral-248m.expanded-f32.gguf \
  > target/qualification-models/tinymistral/expanded-directory.json
```

Use a Python environment with CPU `torch==2.9.1+cpu`, `transformers==4.57.3` and
the exact dependency versions in `scripts/requirements-mistral-reference.txt`.
These are optional qualification
only; they are not Cargo/runtime dependencies. The measured environment is
Python 3.14.4; the report includes versions and loaded code/library hashes.

```sh
uv --no-cache venv --python python3 target/qualification-env
uv pip install --no-cache --python target/qualification-env/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -r scripts/requirements-mistral-reference.txt
target/qualification-env/bin/python scripts/mistral_reference.py \
  --model target/qualification-models/tinymistral/tinymistral-248m.expanded-f32.gguf \
  --manifest target/qualification-models/tinymistral/expanded-directory.json \
  --config target/qualification-models/tinymistral/config.json \
  --tokenizer target/qualification-models/tinymistral/tokenizer.json \
  --output target/qualification-models/tinymistral/transformers-reference.json
cargo build --release -p rci-runtime --example mistral-generate --locked
cargo run --release -p rci-runtime --example mistral-generate --locked -- \
  target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf \
  32 1,450,4996,338 8 128 2048 1 3
python3 scripts/qualify_mistral.py \
  --model target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf \
  --expanded-model target/qualification-models/tinymistral/tinymistral-248m.expanded-f32.gguf \
  --transformers-reference target/qualification-models/tinymistral/transformers-reference.json \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --server /tmp/jxai2-llama-cpp-build/bin/llama-server \
  --quantizer /tmp/jxai2-llama-cpp-build/bin/llama-quantize \
  --rust-example target/release/examples/mistral-generate \
  --work-dir target/qualification-models/tinymistral/qualification \
  --output /tmp/tinymistral-qualified.json
RCI_MISTRAL_MODEL="$(pwd)/target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf" \
  cargo test --release -p rci-runtime --test mistral_checkpoint --locked -- --ignored
```

Multi-part sets use `load_mistral_swa_shards`/`load_mistral_swa_f32_shards`; the
explicit sliding window and one aggregate weight budget apply to the whole set.
The shared shard validation rules are in
[LLAMA_GGUF.md](LLAMA_GGUF.md#multi-part-shards).

Cached numerical records are reused only when their actual executable/model/
library/profile/request descriptors match. Historical reports preserve the source
state measured rather than being rewritten to describe later commits.
