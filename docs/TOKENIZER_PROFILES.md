# Tokenizer profiles and metadata registry

`rci-tokenizer` implements one byte-level ranked BPE engine (`ByteBpe`) with two
selectable pretokenizer profiles, and `rci-runtime` selects a profile from GGUF
metadata only. The SentencePiece profile used by the original Llama checkpoint is
separate and documented in [SPM_TOKENIZER.md](SPM_TOKENIZER.md).

## Profiles

| Family | `tokenizer.ggml.model` | `tokenizer.ggml.pre` | Number split | Source of the split rules |
|---|---|---|---|---|
| `Qwen2` | `gpt2` | `qwen2` | `\p{N}` (one digit per pretoken) | pinned Qwen2 reference, `docs/QWEN2_TOKENIZER.md` |
| `Llama3` | `gpt2` | `llama-bpe` | `\p{N}{1,3}` (runs of up to three digits) | GPT-style Llama 3 split regex |

Both profiles share everything except the numeric rule:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)
| [^\r\n\p{L}\p{N}]?\p{L}+
| NUMBERS
| ?[^\s\p{L}\p{N}]+[\r\n]*
| \s*[\r\n]+
| \s+(?!\S)
| \s+
```

where `NUMBERS` is `\p{N}` for `Qwen2` and `\p{N}{1,3}` for `Llama3`. The
implementation evaluates the alternatives directly over checked-in Unicode
category ranges; no regex engine, backtracking or host Unicode tables are used.
Both profiles use the GPT-2 reversible byte alphabet and decide merges by array
rank (leftmost rank wins, ties broken by position), so the engine is otherwise
shared.

Contraction alternatives are case-insensitive in both profiles. The `Llama3`
profile keeps the Qwen2 Unicode tables because the alternatives other than
`NUMBERS` are identical; it is not claimed to be byte-identical to a specific
upstream Llama 3 implementation beyond that documented regex.

## Selection

`rci_runtime::tokenizer_registry::select_family` accepts only exact values:

| Metadata | Result |
|---|---|
| `model=gpt2`, `pre=qwen2` | `TokenizerFamily::Qwen2` |
| `model=gpt2`, `pre=llama-bpe` | `TokenizerFamily::Llama3` |
| `model` present but another string (e.g. `llama`) | `UnsupportedModel` |
| `model` absent | `Missing("tokenizer.ggml.model")` |
| `model`/`pre` not a string | `NotAString(key)` |
| `pre` absent | `Missing("tokenizer.ggml.pre")` |
| `pre` any other string (`default`, `Qwen2`, ...) | `UnsupportedPre` |

Selection never consults a file name, `general.name`, architecture or catalogue
ID, and there is no default profile or fallback: an unrecognised `pre` is an
error even when the vocabulary would have loaded. `general.name = Llama-3.1-8B`
with `pre=default` is still rejected.

## Loading

```rust
use rci_runtime::{qwen2_tokenizer::QwenTokenizerLoadOptions, tokenizer_registry};

let loaded = tokenizer_registry::load_tokenizer(&mut file, &QwenTokenizerLoadOptions::default())?;
let ids = loaded.tokenizer.encode("Hello", loaded.encode_options(64))?;
```

- `tokenizer_registry::load_tokenizer` parses the GGUF directory, selects the
  family and builds the tokenizer. Tensor payloads are never read.
- `qwen2_tokenizer::load_qwen2_bpe` and `load_llama3_bpe` are fixed-profile
  entry points; each rejects the other profile's `pre`.
- `qwen2_tokenizer::build_byte_bpe(metadata, family, limits)` builds from an
  already parsed directory and does not validate `model`/`pre`; callers that
  need selection must use `select_family`/`load_tokenizer`.
- `crates/rci-runtime/examples/qwen2-tokenize.rs` loads through `load_tokenizer`,
  so the shipped tokenizer-inspection path fixes no `pre` value; its stdout
  key/value contract is unchanged. `qwen2-text` keeps `load_qwen2_bpe` because
  its weights come from the Qwen2-only adapter.
- `QwenTokenizerLoadOptions` carries independent GGUF parse limits and
  `BpeLimits` (vocabulary, merge, piece, input and retained-byte budgets).

The loader validates every `tokenizer.*` key against a fixed allowlist (tokens,
token types, merges, BOS/EOS/unknown/padding IDs, add-BOS/add-EOS booleans,
`add_space_prefix`, `clean_spaces`, `remove_extra_whitespaces`,
`ignore_merges` and `chat_template`); any unknown key, any enabled
space-modifying option, a non-string chat template and out-of-range IDs fail.
The vocabulary must contain all 256 byte-alphabet entries, every normal piece
must stay inside the byte alphabet, merge components and outputs must exist as
normal tokens, duplicate pieces and merge pairs are rejected, exactly one
unknown token may exist and BOS/EOS must be control tokens. The Qwen2 `</s>`
normal-control overlay is applied only for the Qwen2 family. Chat-template
strings are inert metadata here; see [CHAT_AND_SAMPLING.md](CHAT_AND_SAMPLING.md).

## Evidence

- `crates/rci-tokenizer/tests/byte_bpe.rs` (4 tests) pins the profile
  difference: `"12"` is one merged token under `Llama3` and two digit tokens
  under `Qwen2`; `"1234"` splits as `12|3|4` vs `1|2|3|4`; contractions are
  case-insensitive (`we'S`, `we'Re`); both profiles round-trip multi-byte UTF-8,
  newlines, runs of spaces and user-defined special text; `Qwen2Bpe::new`
  remains the Qwen2 profile.
- `crates/rci-runtime/tests/tokenizer_registry.rs` (5 tests) pins every
  selection row above, loads both profiles end to end from a synthetic
  metadata-only GGUF, checks that fixed loaders reject the other profile, that
  unknown tokenizer keys still fail after selection, and that the
  auto-selected path encodes the same IDs as `load_qwen2_bpe` or
  `load_llama3_bpe` for each profile (with a guard that the two profiles still
  disagree on `"12"`).
- Making an unknown `pre` fall back to Qwen2 fails two registry tests; disabling
  the `Llama3` number rule fails the grouping test.

## Not covered

- No real Llama 3 GGUF or trained checkpoint is loaded: the vocabulary,
  merges and token IDs in tests are synthetic (byte alphabet plus a few
  pieces), so no claim is made about matching a published Llama 3 tokenizer on
  text. A pinned per-family differential corpus is still open.
- The registry covers byte-BPE only. `model=llama` (SentencePiece),
  `pre=gpt2`/`mistral`/other upstream values, precompiled character maps and
  added-token post-processing are rejected, not mapped onto a nearest profile.
- No tokenizer configuration is exposed through `rci-core` yet; callers pass
  metadata and limits explicitly.
