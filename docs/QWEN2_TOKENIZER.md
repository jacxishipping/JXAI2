# Bounded Qwen2 byte BPE and text generation

`rci_tokenizer::Qwen2Bpe` implements ranked GPT-2 byte-alphabet BPE with the
**Qwen2** pretokenizer. `rci_runtime::qwen2_tokenizer::load_qwen2_bpe` loads its
metadata without reading tensor payloads. The trained checkpoint is the same
official Qwen2.5-0.5B-Instruct Q8_0 file pinned in [QWEN2_GGUF.md](QWEN2_GGUF.md).
This closes the tokenizer gap for that checkpoint; it does not qualify every
GPT-2, Qwen, SentencePiece or Hugging Face tokenizer configuration.

## Public contract and behavior

- `BpeToken` owns a unique nonempty piece and an explicit kind. Normal pieces use
  the reversible 256-byte GPT-2 alphabet. All 256 normal byte tokens are mandatory.
- `BpeMerge` identifies left/right normal tokens. Array position is the rank;
  token IDs are not ranks. Both inputs and their normal concatenation must exist.
  Duplicate pairs, invalid IDs, missing outputs and invalid alphabets reject.
- The pretokenizer applies ordered contraction, Unicode letter, single-number,
  punctuation/newline and whitespace alternatives. It performs no normalization,
  whitespace cleanup, case conversion of input, or implicit prefix insertion.
  Combining marks are not letters in this Qwen2 profile. Qwen3.5 is different
  and rejected by the loader. Only contractions use the pinned case mapping.
- Ranked merges run iteratively with a priority queue and linked symbols. Lowest
  rank wins; identical-rank occurrences use the leftmost position. Stale pairs
  are checked against live symbol IDs/adjacency. No recursive merge traversal or
  whole-vocabulary scan occurs during ordinary word merging.
- Generic `Tokenizer::encode` uses `parse_special=false`: control/unknown
  spellings remain ordinary text, while **user-defined strings are recognized**.
  `encode_with_specials(..., true)` explicitly recognizes control/unknown strings
  as well. Longest special spellings partition first; equal lengths use ascending
  token ID. Ambiguous equal-length overlapping custom special vocabularies are
  deterministic but are not reference-qualified by this checkpoint.
- BOS/EOS insertion is explicit in `EncodeOptions`. `LoadedQwenTokenizer` exposes
  the GGUF defaults through `encode_options`; the qualified model inserts neither.
  Requested unavailable special IDs reject, and declared IDs must be in range.
- `decode_bytes` preserves arbitrary output bytes, including incomplete UTF-8.
  `Tokenizer::decode` rejects invalid UTF-8 instead of replacing it. Control and
  unknown tokens honor `skip_special_tokens`; user-defined tokens always render
  literally, and unused tokens render zero bytes. No leading-space stripping or
  text cleanup is applied. IDs, token counts and decoded bytes are preflighted.

The pinned llama.cpp version overlays a control attribute onto the trained
vocabulary's normal token 128247, `</s>`. The adapter explicitly represents this
as `BpeTokenKind::NormalControl`: it still participates in ordinary BPE merges,
but explicit special parsing recognizes it and special skipping suppresses it.
The fixture records the raw-GGUF/reference-kind difference `[128247, 1, 7]`.
The low-level constructor accepts this kind explicitly; it does not silently
rewrite a caller's normal tokens. This is a **pinned reference compatibility
rule**, not Unicode normalization or an inferred generation stop policy.

## GGUF and resource boundaries

The loader requires `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=qwen2`,
string tokens/merges and I32 token types, with identical token/type counts.
It supports normal, unknown, control, user-defined and unused types. Byte-type
SentencePiece fallbacks and alternate pretokenizers reject. Unknown tokenizer
keys, malformed arrays/options/IDs, unsupported cleanup/space-prefix/ignore-merge
settings, malformed merge strings and invalid merge operands reject.
`tokenizer.chat_template` is accepted only as an inert string and returned;
**no template is interpreted**, and raw prompt examples do not format chat.

`BpeLimits` defaults:

| Resource | Default |
|---|---:|
| Vocabulary entries | 262,144 |
| Merge entries | 524,288 |
| Control/unknown/user-defined entries, including normal/control overlays | 256 |
| Retained tokenizer vector/string capacities | 64 MiB |
| Individual piece bytes | 32,768 |
| Input UTF-8 bytes | 65,536 |

Retained accounting includes the owned token vector, string capacities, sorted
piece index, ranked merge vector and special index. It excludes fixed inline
fields, static Unicode tables and allocator metadata. The trained GGUF tokenizer
retains **9,872,574 bytes** on the measured host. The wrapper's inert chat-template
string is separate and bounded by `ParseLimits.max_string_bytes` (1 MiB by
default). GGUF parsing and its temporary metadata/merge strings have independent
`ParseLimits`; the tokenizer budget is not a total process RSS limit.

Per-call fragments and symbols are reserved from the bounded input size; a word
queues at most `3 × byte_length` merge candidates over the operation, including
stale candidates. Word merging allocates no concatenated strings. Final token
limits are checked after merges, so an input can merge below its initial byte
count. Output byte counts are checked before allocation. The API is immutable
and supports shared concurrent callers; no per-request state is retained.

## Evidence and scope

Checked-in [Qwen2 BPE fixture](../crates/rci-tokenizer/tests/fixtures/qwen2-bpe.json):

- Complete 151,936-token vocabulary and 151,387 ordered merges extracted from
  the pinned GGUF inspector metadata; every token spelling/type is checked
  against the pinned reference driver, including its documented control overlay.
- **7,334 encode cases** captured through the pinned public llama.cpp C API:
  contractions/case, both sides of Unicode letter/number category boundaries,
  combining marks, CJK/Arabic/Indic/Thai, non-ASCII numbers, whitespace/newlines,
  NUL, emoji/ZWJ, control/user-defined spellings, long repetitive inputs and a
  deterministic random corpus. Cases include explicit special parsing/insertion.
- **2,286 decode cases**, batching every ID with both skip settings and checking
  byte tokens/specials individually. Tests assert actual complete ID coverage,
  exact bytes and strict UTF-8 success/failure.
- Category tables are independent of Rust/Python/OS Unicode releases. The
  generator extracts only letter/number/whitespace facts from pinned
  `unicode-data.cpp` and compares them with compiled reference functions over
  all **1,112,064 valid Unicode scalars**. Default Rust tests repeat the complete
  scalar classification/contraction checksums. No production dependency or
  unsafe code is added.

Six tokenizer integration tests and three metadata-loader tests additionally
cover rank order, leftmost ties/stale pairs, number boundaries, explicit special
behavior, partial UTF-8, malformed data, spare-capacity accounting, input/output
limits, shared callers, deep iterative merges and a payload-read-denying GGUF
reader. Two generated Unicode unit tests cover structural and exhaustive facts.

[Real-GGUF report](qualification/qwen2.5-0.5b-tokenizer.json) records **45** fresh
metadata-load/tokenization comparisons and three raw text-generation cases.
All **24 generated IDs** equal the existing pinned **F32-expanded** reference
continuations, and all generated bytes equal the reference tokenizer. Native
Q8 activation arithmetic is different, as recorded in the original decoder
report; this does not claim native-Q8 token parity. No model conversion, download
or inference-probability rerun was needed for these tokenizer comparisons.

The optional release checkpoint regression now derives the prompts from text,
checks every weight/tokenizer piece mapping and repeats the trained continuations
across 1/4-token chunks and contiguous/block caches with shared retained weights.
Native CI includes the full checked-in tokenizer corpus on x86-64/ARM64. The
large trained inference run is local x86-64 evidence, not native ARM evidence.

Still open: chat-template evaluation, complete checkpoint EOG sets, sampling,
other tokenizer profiles/checkpoints, representative quality and production
performance/memory qualification. Generation uses only the declared GGUF EOS
ID; the observed `</s>` rendering rule does not add a stop ID.

## Reproduction

Use the clean pinned reference source/build and official model from
[QWEN2_GGUF.md](QWEN2_GGUF.md). Large files stay in ignored `target`, outside
small `/tmp` tmpfs storage. No artifact download is performed by these scripts.

```sh
cargo build --release -p rci-runtime --example qwen2-tokenize --example qwen2-text --locked
cargo run --release -p rci-runtime --example qwen2-tokenize --locked -- \
  target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf 'Hello'
cargo run --release -p rci-runtime --example qwen2-text --locked -- \
  target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf 'Hello' 8
```

`qwen2-tokenize` loads through `rci_runtime::tokenizer_registry::load_tokenizer`,
which selects the byte-BPE profile from `tokenizer.ggml.model`/
`tokenizer.ggml.pre` (see [TOKENIZER_PROFILES.md](TOKENIZER_PROFILES.md)); for
the pinned Qwen2.5 GGUF it selects the Qwen2 profile, so the printed IDs and
retained-byte accounting above are unchanged. `qwen2-text` keeps the fixed
`load_qwen2_bpe` entry point because it also loads Qwen2-only weights.

The text example uses raw UTF-8, requires at least one resulting prompt token,
limits prompt plus generation to context 256, chunks prefill at 16 and uses
separate 2 GiB weight/decoder payload limits. Paths use OS strings; text and
numeric flags require valid UTF-8. Generated IDs/bytes and optional valid UTF-8
are printed without lossy repair.

```sh
c++ -std=c++17 -O2 scripts/tokenizer_reference.cpp \
  -I /tmp/jxai2-llama-cpp-reference/include \
  -I /tmp/jxai2-llama-cpp-reference/ggml/include \
  -I /tmp/jxai2-llama-cpp-reference/vendor \
  -L /tmp/jxai2-llama-cpp-build/bin -Wl,-rpath,/tmp/jxai2-llama-cpp-build/bin \
  -lllama -o /tmp/jxai2-qwen-tokenizer-reference
c++ -std=c++17 -O2 scripts/qwen_unicode_reference.cpp \
  -I /tmp/jxai2-llama-cpp-reference/src \
  -L /tmp/jxai2-llama-cpp-build/bin -Wl,-rpath,/tmp/jxai2-llama-cpp-build/bin \
  -lllama -o /tmp/jxai2-qwen-unicode-reference
python3 scripts/generate_qwen_unicode.py \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --reference-unicode-binary /tmp/jxai2-qwen-unicode-reference \
  --output crates/rci-tokenizer/src/qwen/unicode.rs
cargo fmt --all
cargo run --release -p rci-gguf --example inspect-model --locked -- \
  target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf \
  > target/qualification-models/qwen2-directory.json
python3 scripts/generate_qwen_fixtures.py \
  --model target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf \
  --directory-json target/qualification-models/qwen2-directory.json \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --reference-binary /tmp/jxai2-qwen-tokenizer-reference \
  --output crates/rci-tokenizer/tests/fixtures/qwen2-bpe.json
python3 scripts/qualify_qwen_tokenizer.py \
  --model target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf \
  --reference-binary /tmp/jxai2-qwen-tokenizer-reference \
  --unicode-reference-binary /tmp/jxai2-qwen-unicode-reference \
  --rust-tokenize target/release/examples/qwen2-tokenize \
  --rust-text target/release/examples/qwen2-text \
  --output /tmp/qwen2-tokenizer.json
RCI_QWEN2_MODEL="$(pwd)/target/qualification-models/qwen2.5-0.5b-instruct-q8_0.gguf" \
  cargo test --release -p rci-runtime --test qwen2_checkpoint --locked -- --ignored
```

Reports pin sources, model, driver/compiled binaries, actual linked libraries,
fixture/script hashes and the earlier decoder reference report. Generated source
comments also pin the reference Unicode source and compiled helper. Historical
reports retain the source state actually measured; changes elsewhere in the
workspace do not retroactively change their fingerprints.
