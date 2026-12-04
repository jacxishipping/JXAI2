# Original Llama SentencePiece BPE tokenizer

`rci-tokenizer::SentencePieceBpe` implements the original Llama score-priority
BPE algorithm with complete UTF-8 byte fallback. The runtime's
`llama_tokenizer::load_llama_spm` loads its vocabulary, scores, types and options
from a bounded GGUF directory. It does not read tensor payloads. Directory validation still requires the GGUF
parser to recognize all declared tensor types; otherwise tokenizer loading rejects
the file before execution. This closes the
previous token-ID-only text boundary for the explicitly qualified stories260K
checkpoint. It does not complete M7's other model families or tokenizer modes.

## Supported contract

The supported GGUF tokenizer is `tokenizer.ggml.model="llama"`, with equally
sized string `tokens`, float32 `scores` and int32 `token_type` arrays. Supported
types are normal (1), unknown (2), control (3) and byte (6). Every piece must be
nonempty and unique, every score finite, and all 256 uppercase `<0xXX>` byte
pieces must be present exactly once. The unknown ID must identify the unique
unknown token; BOS/EOS IDs must identify controls. Out-of-vocabulary IDs reject,
including UINT32_MAX in BOS/EOS/unknown fields, instead of the reference's
warning-and-default fallback. Metadata omission uses original Llama defaults
BOS=1, EOS=2 and unknown=0. Padding/separator IDs are validated but are not
inserted; UINT32_MAX is accepted as unused for these auxiliary fields.

Original normalization replaces ASCII space with U+2581 and optionally prefixes
one U+2581 to nonempty text. Other whitespace and Unicode remain unchanged:
there is no NFKC, case conversion or whitespace collapsing. The default is to
prefix; a supported `add_space_prefix` boolean can disable it. Text begins as
Unicode scalars, then adjacent vocabulary pairs merge by highest score, with
leftmost position breaking equal-score ties. Stale candidates are discarded.
Symbols that remain outside the vocabulary fall back to individual UTF-8 bytes.

The generic `EncodeOptions` inserts no special tokens by default. Explicit BOS
and EOS insertion counts against `max_tokens`, including on empty input. The
GGUF wrapper exposes `encode_options(max_tokens)` to apply model defaults
(add BOS=true, add EOS=false unless overridden by supported boolean metadata).
Special-looking input strings are plain input, matching reference
`parse_special=false`. No control-string parser or chat template is applied.
User-defined/unused/undefined token types, alternate pretokenizers, precompiled
normalizers, whitespace cleanup and unknown tokenizer metadata fail closed.
`tokenizer.ggml.pre`, if supplied, must be `default`.

## Decode and streaming boundaries

`decode` returns strict UTF-8 or `InvalidUtf8`; it never substitutes replacement
characters. `decode_bytes` handles every token sequence, including a single
incomplete UTF-8 byte. Its `remove_leading_space` flag is explicit. Set it false
for generated continuation chunks so an intended initial space is preserved.
Normal pieces convert U+2581 back to ASCII space; byte tokens render their exact
byte. Unknown/control pieces render literally unless `skip_special_tokens` is
true. Every ID is validated even when skipping is enabled.

Original Llama leading-space removal applies to the first token's rendered
piece, rather than the first non-skipped token. Consequently, decoding encoded
text with an initial BOS and special skipping can retain the prefix space.
This behavior matches the pinned `llama_detokenize` call with
`remove_special=false`; it is deliberately covered in fixtures. Encoding a
literal U+2581 also shares SentencePiece's metaspace ambiguity and is not a
lossless normalization round trip. Use bytes and explicit boundaries when
combining generated chunks; arbitrary individual byte tokens need not form
valid UTF-8 until subsequent tokens arrive.

## Resource and ownership limits

The tokenizer owns immutable tokens and a sorted lookup index, sharing safely
through `Arc`. Construction takes ownership of piece strings without copying
them. Defaults cap vocabulary at 262,144 entries, individual pieces at 32,768
bytes, retained vector/string capacities at 32 MiB and encode input at 65,536
UTF-8 bytes. Retained payload includes token-vector capacity, actual string
capacities and lookup-index capacity. Inline fields, allocator bookkeeping and
process RSS are outside this number. `token(id)` returns an immutable definition.

Encode normalizes into a separate bounded string and uses an iterative symbol
list plus a priority queue. For n Unicode symbols after normalization, at most
n-1 initial candidates and two new candidates per successful merge are inserted;
there are at most n-1 successful merges. Queue reservation uses 3n entries.
There is no recursive resegmentation. Input size bounds intermediate work;
output-token limits are checked after merges because compression can turn many
symbols into one token. Decode counts its rendered bytes before reserving the
output, respecting token/byte limits. These controls are not a process-wide
memory-admission policy. GGUF parser metadata is temporarily resident alongside
typed token construction and has a separate `ParseLimits` budget.

## Reference and checkpoint evidence

The checked-in [fixture](../crates/rci-tokenizer/tests/fixtures/stories260k-spm.json)
contains the complete 512-token vocabulary, **884 encode cases and 1,029 decode
cases** captured through the pinned llama.cpp public C API at revision
`59b716523f1ba73be12a9f0f51eb4c072b7fa523`. The qualification-only C++ driver
implements no tokenizer algorithm. Provenance records model, driver, executable,
generator and linked reference-library hashes. The generator requires the pinned
model hash and a clean reference source tree. Inputs include empty strings,
repeated whitespace, NUL, combining forms, multilingual text, emoji, metaspace,
special-looking strings, deterministic generated strings and Unicode scalars.
Decode records cover each vocabulary ID with both special-rendering settings,
plus byte sequences that include malformed UTF-8. All IDs and bytes match exactly.

Additional tests cover highest-score/leftmost ties, stale candidates, malformed
vocabularies/scores, exact output bounds, spare capacities, four concurrent shared
callers and an 8,192-deep merge construction without recursive stack growth.
GGUF tests load the real vocabulary from independent serialized metadata while
refusing every tensor-payload read; unsupported fields, types, flags and parser
limits reject explicitly.

The [real-GGUF report](qualification/stories260k-spm.json) records 30 tokenizer
comparisons and three text-generation comparisons for **each of F32, Q4_0,
Q8_0 and BF16**: 120 tokenizer cases and 192 generated tokens in total. Text
prompts `""`, `"Once upon"`, and `"a little g"` produce the previously qualified
prompt IDs and 16 greedy IDs per prompt. Generated bytes match the pinned C API.
The weight artifacts are checked against their existing qualification hashes;
Q4/Q8 artifacts retain F32 norms and FFN-down projections; BF16 retains F32
norms. Original Q4/Q8/BF16 token expectations come from their F32-expanded reference
runs. These real-model runs used local x86-64, not a native ARM checkpoint run.
An optional regression repeats all four formats across 1/16-token prefill chunks
and contiguous/block KV caches. Native CI runs all checked-in fixtures and GGUF
metadata tests without model downloads.

These results establish this checkpoint and declared tokenizer layout. They do
not establish every SentencePiece model, unigram/GPT-2/Qwen tokenization, special
string parsing, chat templates, representative model quality, Unicode
normalization beyond the stated rules or tokenizer performance qualification.

## Usage and reproduction

```sh
cargo run --release -p rci-runtime --example llama-tokenize --locked -- \
  /tmp/jxai2-models/stories260K.gguf 'Once upon'
cargo run --release -p rci-runtime --example llama-text --locked -- \
  /tmp/jxai2-models/stories260K.gguf 'Once upon' 16
```

`llama-text` uses context 256, at most 256 requested new tokens and a 256 MiB
decoder payload budget. It checks the full ID-to-piece mapping between the two
loads, bounds prompt plus requested generation, and prints exact generated IDs,
bytes and optional valid UTF-8. It does not repair partial UTF-8 or provide a
chat frontend. Keep the GGUF immutable across tokenizer and weight loading.

Use the pinned model/source/build from [LLAMA_QUALIFICATION.md](LLAMA_QUALIFICATION.md)
and the derived models in [QUANTIZED_QUALIFICATION.md](QUANTIZED_QUALIFICATION.md)
and [BF16_QUALIFICATION.md](BF16_QUALIFICATION.md).

```sh
c++ -std=c++17 -O2 \
  -I /tmp/jxai2-llama-cpp-reference/include \
  -I /tmp/jxai2-llama-cpp-reference/ggml/include \
  -I /tmp/jxai2-llama-cpp-reference/vendor \
  scripts/tokenizer_reference.cpp -L /tmp/jxai2-llama-cpp-build/bin \
  -Wl,-rpath,/tmp/jxai2-llama-cpp-build/bin -lllama \
  -o /tmp/jxai2-tokenizer-reference
python3 scripts/generate_spm_fixtures.py \
  --model /tmp/jxai2-models/stories260K.gguf \
  --reference-source /tmp/jxai2-llama-cpp-reference \
  --reference-binary /tmp/jxai2-tokenizer-reference \
  --output crates/rci-tokenizer/tests/fixtures/stories260k-spm.json
cargo build --release -p rci-runtime --example llama-tokenize --example llama-text --locked
python3 scripts/qualify_spm.py \
  --f32-model /tmp/jxai2-models/stories260K.gguf \
  --q4-model /tmp/jxai2-quant-qualification/stories260K-Q4_0-f32down.gguf \
  --q8-model /tmp/jxai2-quant-qualification/stories260K-Q8_0-f32down.gguf \
  --bf16-model /tmp/jxai2-bf16-qualification/stories260K-BF16.gguf \
  --rust-tokenize target/release/examples/llama-tokenize \
  --rust-text target/release/examples/llama-text \
  --reference-binary /tmp/jxai2-tokenizer-reference \
  --output /tmp/stories260k-spm.json
RCI_STORIES260K=/tmp/jxai2-models/stories260K.gguf \
RCI_QUANT_STORIES_DIR=/tmp/jxai2-quant-qualification \
RCI_BF16_STORIES=/tmp/jxai2-bf16-qualification/stories260K-BF16.gguf \
  cargo test -p rci-runtime --test spm_checkpoint --locked -- --ignored
```
