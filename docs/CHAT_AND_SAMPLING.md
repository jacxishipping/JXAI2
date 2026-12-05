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

## Open: chat templates

Not implemented. No module parses `tokenizer.chat_template`, renders messages,
tools or system prompts, or returns a rendered token stream. The template string
is currently retained as inert metadata by the Qwen2 tokenizer loader and is
never executed, which remains the intended safety model: templates stay data.
The roadmap calls for a documented mini-Jinja subset with explicit rejection of
unsupported constructs and pinned reference conversations per family; that work,
its rejection tests and its per-family corpus are outstanding.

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
