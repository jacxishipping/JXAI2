# Native trained-checkpoint qualification

The `Trained checkpoints` jobs in `.github/workflows/ci.yml` execute the same
seven-artifact corpus on native `ubuntu-24.04` x86-64 and `ubuntu-24.04-arm`
ARM64 runners. They run on pushes, pull requests and manual dispatch. Each job
has a 45-minute limit; a failed download, conversion, hash, token or boundary
check fails the job. A default test run still skips the large optional tests.

## Corpus preparation

`scripts/prepare_checkpoint_corpus.py` downloads four public files at the
repository revisions in [the canonical catalogue](compatibility.json). It
reproduces the three tiny Q4_0/Q8_0/BF16 derivatives using `llama-quantize`
from commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. CI checks out that exact
source and builds the converter natively with native CPU tuning and OpenMP off.
This C++ tool is a test-data preparation dependency, not a runtime dependency.

Every file must match both the catalogue's complete-file length and SHA256,
including locally generated variants on ARM64. A different-but-plausible
conversion fails. Existing files are fully verified before reuse; corrupt
files fail without replacement. Downloads use bounded chunks and reject
truncation or excess bytes independently of HTTP content-length headers.
New downloads and conversions use temporary files in the destination directory
and are renamed only after verification. A failed preparation emits no new
manifest. The complete `files.json` maps all checkpoint IDs to absolute paths.

The files total approximately 1.24 GB. No expanded large FP32 files, Python
ML packages, gated original weights, tokens or cloud credentials are needed.
Derived files retain the original qualification's F32 FFN-down override where
the 172-element dimension is not a complete quantization block.

## Executed checks and retained evidence

1. Build the registered generator in release mode and run `qualify_registry.py`.
   Independently capture file hashes in Python and verify Rust's complete-file
   identity, strict adapter, attention policy, dimensions, retained payload and
   one committed greedy token for every entry. Reports record the actual host
   architecture, compiler, source and binary fingerprints.
2. Run all eight optional runtime checkpoint tests in release mode, sequentially:
   registry, original Llama, Q4/Q8, BF16, SPM text, Qwen2 text, Mistral and Gemma3.
   The existing architecture tests check longer pinned continuations and
   reference/online/blocked cache paths, including Mistral's window-32 and
   Gemma's window-512 transitions. `--test-threads=1` bounds concurrent model
   residency. The eight tests cover seven model files because some tests share
   artifacts or exercise several retained formats.
3. Generate selected intermediate references using the pinned upstream GGUF
   reader/dequantizer and NumPy 2.5.5, then run the additional ignored library
   test across all seven exact artifacts. It compares actual scaled embeddings
   and first-block attention-normalized residuals against independent FP64 norm
   mathematics. [Protocol and local evidence](CHECKPOINT_INTERMEDIATES.md) state
   the two-point scope, tolerance and raw-data retention. Native execution of
   this newly added stage remains pending; the historical eight-harness results
   below do not imply it already ran.
4. Upload `trained-checkpoints-<runner>` even on failure: registry JSON when
   produced, preparation provenance, intermediate reference JSON and test log,
   regression stdout/stderr, CPU JSON,
   compiler identity, conversion source revision, binary/shared-library hashes,
   CMake configuration and conversion logs. `pipefail` preserves test failures
   when output is also captured with `tee`.

These jobs extend native model-path regression coverage. They do not rerun
independent Transformers/llama.cpp numerical oracles, establish representative
task quality, benchmark CPU performance, audit dependencies or qualify every
member of a model family. Historical mathematical reports retain their original
source fingerprints. Passing this corpus is one M8 gate, not full release
acceptance.

## Reproduction

Build the converter from the exact revision above; then:

```sh
python3 -m unittest discover -s scripts -p 'test_*.py'
python3 scripts/prepare_checkpoint_corpus.py \
  --directory target/checkpoint-corpus \
  --quantizer /path/to/pinned-build/bin/llama-quantize
cargo build --release -p rci-runtime --example registered-generate --locked
python3 scripts/qualify_registry.py --files target/checkpoint-corpus/files.json \
  --rust-example target/release/examples/registered-generate \
  --output target/checkpoint-corpus/registry.json
```

The workflow contains the complete environment-variable map and exact command
for all eight ignored tests. The preparation script's converter path is supplied
by the caller; outside CI its provenance is the caller's responsibility. Output
hashes are always enforced. Unit tests cover exact download/reuse, truncation,
oversized input, wrong digest and preservation/rejection of a corrupt cache.

## Validation status

Registry commit `f0a14e4` passed the original default native jobs in CI run
`47366220038`; those jobs did not execute trained-model tests. Locally, the new
preparation script fetched the pinned tiny FP32 file, regenerated all three
derivatives with exact matching hashes and verified the existing three larger
files.

Commit `d572d02` passed all four jobs in run `47370121481`: both default jobs
and both trained-checkpoint jobs. The [retained evidence index](qualification/checkpoint-native-ci.json)
includes the successful job results and hashes of every downloaded artifact
file. The committed evidence includes each host's exact-identity report,
CPU report and compressed complete regression log:

| Native runner | Seven exact artifacts | Eight release regressions | Identity report | Regression log |
|---|---|---|---|---|
| x86-64 Intel Xeon Platinum 8573C | Passed | Passed | [report](qualification/checkpoint-native-x86_64.json) | [raw log](qualification/checkpoint-native-x86_64-regressions.log.gz) |
| ARM64 Neoverse N2 | Passed | Passed | [report](qualification/checkpoint-native-aarch64.json) | [raw log](qualification/checkpoint-native-aarch64-regressions.log.gz) |

Both reports identify Rust source fingerprint
`f4d084d852f6ea203da75f1c729fdd9f902195ba45f5ebc7be22a54f889d2a11`.
This proves the listed trained-model regressions on these native hosts, including
the longer hybrid/window transitions. It does not retroactively rerun the
independent mathematical oracles or establish speed/quality on arbitrary CPUs.


## Accepted version 1 source snapshot

Release `v1.0.0` at `bac79680ae7049f9cc230726d975fe25ef29f07e` passed all four
native jobs in run `47434817385`. Both hosts verified all seven exact artifacts,
all eight trained integration harnesses, 80 shared-admission cases and 16,896
selected intermediate values, including actual GGUF v3 headers and exact repeated
full logits after reset. Complete raw evidence is preserved in the published
qualification bundle; see [publication verification](qualification/v1.0.0-release.json).
Earlier snapshots above retain their own identities rather than being relabelled.
