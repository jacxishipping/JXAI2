# Quantization quality on the designated TinyStories validation shard

This evaluation extends the four-story smoke corpus with 128 deterministically
sampled stories from the validation shard designated by the checkpoint author's
published training recipe. It compares the registered stories260K FP32,
Q4_0 + FP32 down, Q8_0 + FP32 down and BF16 files. It does not establish quality
for the larger Qwen, Mistral or Gemma checkpoints or other quantizations.

## Dataset identity and split provenance

The [provenance record](qualification/heldout-corpus.json) pins the dataset
repository revision, complete archive length/SHA256, selected member length/SHA256
and author training-source revision/file hashes. The complete 1,608,001,638-byte
compressed archive was streamed and verified, and all 50 JSON member headers
inspected. Only `./data00.json`, the first sorted JSON shard, was retained locally.
It contains 100,000 stories. No raw dataset text is committed to this repository.

The pinned author `tinystories.py` excludes the first sorted shard from the
weight-training split and uses it for validation. This is the appropriate split
for the documented stories260K recipe; the separate public `TinyStories-valid.txt`
is not silently substituted. This evidence cannot independently prove all
historical inputs to the released weights. The published tokenizer-training
recipe uses the first ten shards, including validation; therefore this is a
weight-training holdout under that recipe, **not** data unseen by tokenizer
training. Exact/semantic duplicates between shards have not been excluded.

## Protocol fixed before measurement

- Rank every source index by SHA256 of UTF-8 `JXAI2-M4-heldout-v1` followed by its
  eight-byte little-endian index; take the lowest 128 ranks, then use shard order.
  Neither text, token length nor measured output influences selection. Stories
  are not silently filtered after selection.
- Strip leading/trailing text whitespace as in the author preprocessing. Encode
  BOS and no EOS. Verify every complete selected tokenization exactly against
  the pinned native llama.cpp tokenizer driver before scoring.
- Use each story's first 257 IDs at most: the first 256 are teacher-forced inputs
  predicting the following 256 targets. A short story contributes all available
  targets. Reset context between stories; never join unrelated documents.
- Score all vocabulary logits using stable log-sum-exp. Aggregate by target
  tokens: mean NLL is total negative log-likelihood divided by targets, and
  perplexity is its exponential. This is a prefix/context-256 protocol, not
  whole-document/full-shard perplexity or reproduction of the author's training
  validation loss.
- Compare each format with FP32 on identical targets. Report next-token target
  accuracy, greedy agreement and mean total variation; these are language-model
  measurements, not semantic coherence or downstream reasoning task scores.
- Obtain 95% percentile intervals from 2,000 paired document bootstrap resamples
  with the recorded fixed seed. Each draw keeps a document's tokens together;
  intervals do not assume individual tokens are independent. Perplexity ratios
  use paired NLL differences before exponentiation. No quality threshold was
  selected after observing results.

The JSON report retains per-document source indices, stripped-text and used-ID
hashes, complete/used token counts, losses, agreement counts and aggregate
statistics. It pins model, catalogue, reference executable/libraries, Rust source,
Rust executables, Python helpers, method tests and this dataset provenance.

## Recorded result

The [local x86-64 report](qualification/stories260k-heldout-quality.json) contains
32,439 next-token targets per format across all 128 selected documents. Each
document contributes at most 256 targets under the protocol above.

| Format | Perplexity | Ratio to FP32 | 95% paired ratio interval | Next-token accuracy | Greedy agreement with FP32 |
|---|---:|---:|---:|---:|---:|
| FP32 | 3.407366 | 1 | [1, 1] | 66.103% | 100% |
| Q4_0 + FP32 down | 3.748878 | 1.100227 | [1.093177, 1.107112] | 63.572% | 84.722% |
| Q8_0 + FP32 down | 3.408540 | 1.000344 | [1.000060, 1.000655] | 66.050% | 99.054% |
| BF16 | 3.407104 | 0.999923 | [0.999787, 1.000040] | 66.096% | 99.602% |

Q4_0 increases measured perplexity by approximately 10.02% and reduces target
accuracy by 2.531 percentage points. Q8_0's measured increase is approximately
0.034%, with a 0.052 percentage-point accuracy reduction. BF16's small apparent
perplexity improvement is not established by the paired interval, which includes
one. These are measured degradation estimates for this named model/protocol,
not universal quality guarantees or claims that quantization improves a model.
The earlier four-story smoke result and these estimates intentionally retain
their different corpus definitions and source hashes.

## Reproduction

Use the pinned local four-format corpus and tokenizer driver described in
[SPM_TOKENIZER.md](SPM_TOKENIZER.md). The preparer downloads and verifies the
complete archive when the shard is absent; subsequent runs verify its pinned
length/hash and avoid redownloading. It stores only the 140,424,235-byte selected
shard, verifies before publishing and rejects a corrupt existing shard unchanged.

```sh
python3 scripts/prepare_quality_corpus.py --directory target/heldout-quality
cargo build --release -p rci-runtime \
  --example llama-tokenize --example llama-logits --locked
python3 scripts/qualify_heldout_quality.py \
  --files target/qualification-models/registry-files.json \
  --shard target/heldout-quality/data00.json \
  --rust-logits target/release/examples/llama-logits \
  --rust-tokenize target/release/examples/llama-tokenize \
  --reference-binary /tmp/jxai2-tokenizer-reference \
  --output heldout-quality.json
python3 -m unittest discover -s scripts -p 'test_*.py'
```

The new integrity/method tests check complete-archive and shard identity, missing
or earlier members, trailing/truncated data, bounded reads, publication only
after verification, streaming array boundaries/escapes, teacher-forced alignment,
stable analytic NLL and deterministic token-weighted paired bootstrap behavior.
