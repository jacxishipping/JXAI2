# Selected trained-checkpoint intermediate comparisons

The [test plan](../TEST_PLAN.md#4-model-acceptance) requires selected intermediate
tensors to be compared with a reference for each supported model. Existing
trained reports compare full output distributions and continuations, while
synthetic mathematical tests cover individual operators. This additional check
observes **actual loaded decoder execution** at two internal points for every
one of the seven exact catalogue artifacts:

1. The three-token embedding residual, after Gemma's embedding scale if present.
2. The first block's input-attention RMS-normalized residual.

These are deliberately selected points, not a complete layer/attention trace.
They check checkpoint row layout/dequantization, embedding-width handling,
Gemma scaling, loaded norm multipliers and epsilon with real retained weights.
They do not independently validate later layers, rotary/attention masks, caches,
tokenizers or full generation; the existing model/decoder reports remain required.

## Independent reference

`scripts/checkpoint_intermediate_reference.py` requires the unchanged upstream
GGUF reader/dequantizer at llama.cpp revision
`59b716523f1ba73be12a9f0f51eb4c072b7fa523` and NumPy **2.5.5**. It imports only
the reader/quantization modules from that clean checkout, recording their source
hashes; it does not substitute Rust's GGUF reader or decoder mathematics.

Every complete model SHA-256 must match catalogue schema 2 before use and remain
unchanged after generation. Only the three selected packed embedding rows are
expanded; there is no full-vocabulary or full-model FP32 expansion. Gemma's
embedding multiplier is rounded to F32, matching the declared FP32 operation.
The independent norm calculation uses NumPy FP64 squares/mean/sqrt and F32
GGUF multipliers promoted to FP64. Gemma GGUF already contains shifted norm
multipliers; no additional offset is invented. Each artifact's actual epsilon,
prompt IDs, storage format, shape and arrays are recorded in the reference JSON.

## Production versus test instrumentation

The observation module and both call sites are behind `#[cfg(test)]`; production
libraries/binaries have no trace hook, public trace API or extra allocations.
The ignored library test enables capture only in its own thread and copies just
the two small tensors. A guard clears capture on success or unwind. Other unit
tests do not capture values. Test-only snapshots are not charged as production
decoder payload or used in performance reports.

The test separately verifies exact checkpoint identity through the normal registry
loader, checks prompt/shape/reference identity and all finite values, and compares
every observed element with `3e-5 * (1 + abs(FP64 reference))` absolute error.
It also checks the actual full decoder logits are finite. A missing/duplicate
artifact, missing observation, invalid shape, nonfinite value or exceeded bound
fails. It requires no changes to the public SDK API.

Raw arrays are generated into local/CI evidence rather than checked into source.
The committed result summary retains model identities, reference/source/tool
hashes, prompts/shapes, counts and observed maximum errors with the complete Rust
test log. These reference arrays are qualification data, not a new bundled model
or a license grant over external assets.

The [local result](qualification/checkpoint-intermediates-local.json) records
fourteen tensor comparisons and **16,896 checked values**, all within the stated
bound. Largest observed absolute norm errors are below `5.44e-7` for the four
stories formats, `3.12e-7` for Qwen2 and `2.54e-7` for TinyMistral. Gemma's is
`7.252e-5`; its larger reference magnitudes are covered by the element-wise
relative term, rather than a flat `3e-5` absolute threshold. The complete passing
Rust log is retained compressed. An initial setup attempt ran before reference
generation finished and failed on the missing JSON before model comparison;
the actual dependent comparison subsequently passed all seven files.

Native Rust run `47422767036` passed the same fourteen comparisons and 16,896
values independently on x86-64 and AArch64, followed by all eight trained
integration harnesses. The [native evidence index](qualification/checkpoint-intermediates-native-ci.json)
preserves each host identity, raw-reference hash, comparison summary and complete
compressed test log. Both builds identify their actual source commit/fingerprint.

The test now additionally reads each identity-verified file's real GGUF header
(all seven are v3), resets the decoder, checks every layer cache length is zero,
then repeats the prompt and requires exact equality of **all** vocabulary logits
with the first run. This checks repeatability within that decoder/configuration,
not bit equality across CPUs or different kernels. The
[local extension result](qualification/checkpoint-reset-repeat-local.json) passed
all seven files. Both native hosts subsequently passed the extension in the
accepted release run `47434817385`; the published version 1 qualification bundle
retains their complete reference/test logs and source identities.

## Reproduce

Use the existing exact seven-file map and a clean pinned llama.cpp checkout:

```sh
python3 -m venv target/intermediate-reference-env
target/intermediate-reference-env/bin/pip install 'numpy==2.5.5'
target/intermediate-reference-env/bin/python scripts/checkpoint_intermediate_reference.py \
  --files /path/to/seven-file-map.json \
  --reference-source /path/to/pinned/llama.cpp \
  --output /path/to/intermediate-reference.json

# Wait for reference generation to finish before running this dependent test.
RCI_CHECKPOINT_FILES=/path/to/seven-file-map.json \
RCI_INTERMEDIATE_REFERENCE=/path/to/intermediate-reference.json \
  cargo test --release -p rci-runtime --lib --locked \
    registered_checkpoint_intermediates_match_pinned_reference \
    -- --ignored --test-threads=1 --nocapture
```

The native trained-checkpoint jobs now perform these stages sequentially on
x86-64 and ARM64 and retain reference JSON plus test stdout/stderr. This is one
additional ignored library test spanning all seven artifacts, alongside the
existing eight integration-test harnesses. Default workspace tests still do not
run the large local-file checks. CI execution must be observed separately after
push; configuration alone does not qualify either native platform.
