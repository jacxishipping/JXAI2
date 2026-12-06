# Chat and sampling

This page records the implemented M12 text-side surface and the parts of the
roadmap M12 scope that are still open. It is deliberately narrower than the
milestone exit criteria: sampling policies and stop conditions are implemented
and tested, while chat-template execution and generalized tokenizer profiles are
not.

## Implemented: sampling policies

`rci_runtime::sampling` selects tokens from an explicit finite-logit row.

- `SamplerConfig` covers temperature, top-k, nucleus (top-p), min-p and
  repetition/frequency/presence penalties over a bounded recent-token window,
  with a `seed` for reproducible selection.
- `temperature = 0` is exactly greedy selection after penalties: the highest
  modified logit wins, ties go to the lowest token ID.
- Selection order is descending modified probability then ascending token ID, so
  a seed and logit sequence reproduce bit-identically across platforms.
- `SamplingGenerator` in `rci_runtime::generation` drives the sampler over the
  incremental decoder with the same lifecycle, cancellation, context and
  stop-token semantics as `GreedyGenerator`.

See [SAMPLING.md](SAMPLING.md) for the policy definitions, bounds and evidence.

## Implemented: stop conditions

`rci_runtime::stop` provides the two stop mechanisms a token-level generator can
support.

- `StopIds::new(ids, vocabulary)` validates a set of end-of-generation token IDs
  before any decoder state is touched: IDs outside the vocabulary, duplicates
  and a zero vocabulary are rejected. Attach the set with
  `GreedyGenerator::with_stop_ids` or `SamplingGenerator::with_stop_ids`; the
  method composes with every constructor, including the chunked and cancellable
  ones.
- A matching token is committed like any other generated token, increments
  `generated_tokens()`, appears in the decoder cache and in the sampler's penalty
  history, and only then reports `StopReason::StopId(id)`. Later calls return
  `None`. A configured `GenerationConfig::stop_token` keeps priority and still
  reports `StopReason::StopToken`.
- `TextStopMatcher::new(sequences)` validates literal stop strings (empty and
  duplicate strings are rejected) and matches them over decoded text fed through
  `push(&str)`. It holds back only the longest suffix that is still a prefix of a
  stop string, so a marker split across independently decoded tokens is still
  detected; everything else is emitted immediately. The earliest match wins,
  ties at one start position prefer the longest sequence, and the event reports
  the matched sequence index plus the text to emit, excluding the marker.
  `finish()` releases text held at end of stream.

Token-ID stops and decoded-text matching are separate on purpose: a stop string
may span several tokens and need not align with token boundaries, so it cannot be
decided from logits or IDs alone. The caller decodes each accepted token and
feeds the new text to the matcher.

### Evidence

`crates/rci-runtime/tests/stop.rs` (11 tests) covers ID validation, every
first-occurrence stop ID reporting its own reason with committed progress in both
generators, `stop_token` precedence, sampler penalty history after a stop, stop
string validation, chunk-split matching, same-chunk matching, earliest/longest
tie-breaking, pass-through text, held-back prefixes and UTF-8 boundaries.
`crates/rci-runtime/tests/generation.rs` and `tests/sampling.rs` continue to
cover the single stop-token path.

Temporarily removing the `StopIds` check in `next_controlled` makes the new
stop-ID tests fail, so they exercise the new path rather than the existing
limit checks.

## Implemented: chat templates

`rci_runtime::chat` renders a GGUF `tokenizer.chat_template` string. It is a
bounded mini-Jinja subset implemented in the runtime, not a general Jinja engine
and not a template execution facility: templates remain data, and every construct
outside the subset is rejected with a typed error carrying a byte offset. No
construct is silently dropped or approximated.

### Supported subset

| Area | Supported |
|---|---|
| Delimiters | `{{ expr }}`, `{% statement %}`, `{# comment #}` |
| Whitespace control | `{{-`, `-}}`, `{%-`, `-%}`, `{#-`, `-#}` trim adjacent whitespace |
| Statements | `if` / `elif` / `else` / `endif`, `for name in expr` / `endfor`, `set name = expr` |
| Loop data | `loop.index0` (0-based), `loop.index` (1-based), `loop.first`, `loop.last` |
| Operators | `==`, `!=`, `+` (string concat for two strings, integer add for two integers), `and`, `or`, `not` |
| Filters | `trim` only |
| Literals | single/double-quoted strings with `\n`, `\r`, `\t`, `\\`, `\'`, `\"`; decimal integers; `true`/`false` (`True`/`False`) |
| Paths | `ident`, `ident.name`, `ident[expr]` (string key on a map, integer index on a list), parentheses |
| Output | strings as-is; integers and booleans stringified (`1`, `true`) |

Available values are exactly `messages` (list of maps with `role` and
`content`), `add_generation_prompt`, `bos_token`, `eos_token`, the loop variable
inside `for`, `loop`, and names created by `{% set %}`. Special-token insertion
points are ordinary text: a template that writes `<|im_start|>` or `bos_token`
emits exactly those bytes.

### Explicitly rejected

Every other tag (`macro`, `call`, `filter`, `include`, `import`, `raw`, `with`,
`block`, `extends`, `do`, ...); every other filter; function calls such as
`raise_exception(...)`; property access on non-maps; indexing with the wrong key
type or out of range; unknown variables (including `tools`) and properties;
`elif`/`else` outside an `if` or after `else`; unclosed or mismatched blocks;
malformed delimiters, tags and expressions; `for` over a non-list; mixed-type
`+`; printing a list or a map; empty message roles; and output above
`MAX_RENDERED_BYTES` (8 MiB).

### API

```rust
let template = ChatTemplate::parse(gguf_chat_template)?;
let prompt = template.render(&ChatRequest {
    messages: &[ChatMessage::new("user", "hello")],
    add_generation_prompt: true,
    bos_token: "<|begin_of_text|>",
    eos_token: "<|eot_id|>",
})?;
let ids = render_chat_tokens(&template, &request, &tokenizer, EncodeOptions::default())?;
```

`render_chat_tokens` encodes the rendered text with the caller's `Tokenizer`, so
the template path is exercised together with a real tokenizer rather than
producing a string nobody encodes. Errors are `ChatTemplateError` (typed,
offset-indexed) or `ChatPromptError` for tokenizer failures.

### Evidence

`crates/rci-runtime/tests/chat.rs` (10 tests) covers exact Llama-3-style and
ChatML-style prompt bytes (including `{% set %}`, `loop.*`, `trim`, `if`/`elif`,
comments and whitespace control), determinism, `for`/`set` scoping, the output
cap, empty roles, a tokenizer round trip via `ByteTokenizer`, and one assertion
per documented exclusion. Replacing the unsupported-tag error, the unknown-
variable error, the unclosed-block error or the filter allowlist each makes the
exclusion test fail.

### Remaining limits

No tools/multi-modal message rendering, no template inheritance or macros, no
slicing such as `messages[1:]`, and no `raise_exception`. Not every GGUF
`tokenizer.chat_template` in the wild uses only this subset, so an unsupported
string fails loudly instead of rendering incorrectly. No per-family pinned
conversation corpus is measured yet: the vector for that claim is still open.

## Open: tokenizer profiles

Not implemented. The workspace still ships the two qualified tokenizers from
v1.0 (Llama SentencePiece and Qwen2 byte BPE). There is no Llama 3/GPT-style
byte BPE, no additional SentencePiece normalizer/byte-fallback modes and no
metadata-selected tokenizer registry. Completing this needs reference
vocabularies and differential corpora per family, which are external artifacts.

## Remaining limits

No logit bias, typical sampling, mirostat, grammar-constrained decoding or
sampler-state serialization. Penalties only see the bounded window, not the full
context. Stop-string matching is exact, case-sensitive and performs no Unicode
normalization or whitespace folding. No model-quality claim is implied.
