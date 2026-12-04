# GGUF parser coverage-guided fuzzing

`fuzz/fuzz_targets/gguf.rs` drives the production `GgufInfo::read` parser through
libFuzzer with AddressSanitizer, debug assertions and overflow checks. It
complements the existing proptest arbitrary-byte/mutated-directory tests and
explicit malformed-fixture tests. It does not replace those deterministic
regressions or establish an exhaustive safety proof.

## Scope and invariants

Each input is parsed with both default production limits and a tighter policy:
64 metadata entries/tensors, 4096 bytes per string, 16384 total string bytes,
2048 value nodes, 1024 array elements, nesting depth 8 and 65536 directory bytes.
The harness and campaign both cap input at 65536 bytes. Successful parses must
satisfy alignment, rank, positive dimensions, checked tensor element/byte
arithmetic, complete in-file ranges, nonoverlapping tensor payloads and configured
entry/count limits. Metadata-only files may end before their aligned payload
origin, matching the parser's existing contract.

Every successful parse is repeated through a reader that panics if the parser
attempts to read tensor payload bytes. Seeking still exposes the real file
length. The repeated metadata and tensor count must match. Errors are valid
outcomes for arbitrary inputs; panics, invariant violations, sanitizer errors,
timeouts and memory-limit failures fail the campaign.

`scripts/seed_gguf_fuzz.py` deterministically generates 38 small seeds covering
v2/v3, every supported tensor storage type, all metadata scalar types, strings,
string arrays, eight-level nested arrays, multiple tensor ranges, explicit
alignments and rejection cases for huge counts, duplicates, zero alignment and
truncated directories. The seeds are generated rather than copied from model
weights. Mutation may subsequently add/minimize files in the corpus directory.

## Pinned execution

The fuzz project has a separate workspace/lockfile and is excluded from ordinary
inference builds. Its libFuzzer dependency is `libfuzzer-sys = 0.4.10`. The
validated tool combination is nightly `2025-03-01` and `cargo-fuzz 0.13.1`.
No inference runtime dependency, parser behavior or library MSRV is changed.

```sh
rustup toolchain install nightly-2025-03-01 --profile minimal
cargo +nightly-2025-03-01 install cargo-fuzz --version 0.13.1 --locked
cargo +nightly-2025-03-01 fetch --manifest-path fuzz/Cargo.toml --locked
python3 scripts/seed_gguf_fuzz.py
CARGO_NET_OFFLINE=true cargo +nightly-2025-03-01 fuzz run gguf -- \
  -max_total_time=180 -max_len=65536 -rss_limit_mb=512 -timeout=10 -seed=260260
```

Run longer campaigns by raising the duration. A fixed seed controls random
choices, but time-limited execution counts and discovered coverage vary with the
compiler, CPU and runtime. libFuzzer's `cov` counter is an instrumentation metric,
not a source-line coverage percentage. `rss_limit_mb` is the campaign's process
memory guard, not a proof of the parser's exact heap bound.

The [fuzz workflow](../.github/workflows/parser-fuzz.yml) runs a three-minute
campaign on parser/harness changes, pull requests, manual dispatch and a weekly
schedule. It retains the raw log, source/lock/tool fingerprints, compiler,
generated/mutated corpus and crash artifacts even on failure. It fetches locked
dependencies before running offline and rejects subsequent lockfile drift.

## Failure reproduction

A failure input is saved under `fuzz/artifacts/gguf/`. Preserve the workflow
evidence, then replay the exact file with the same toolchain and locked sources:

```sh
cargo +nightly-2025-03-01 fuzz run gguf fuzz/artifacts/gguf/crash-HASH -- -runs=1
```

Minimize it with `cargo fuzz tmin`, diagnose the failing invariant, and add a
deterministic parser regression before changing production behavior. A campaign
timeout is a failed qualification, not a reason to suppress the input.

## Limits

This target fuzzes the directory parser and its successful-output invariants.
It does not execute untrusted weight payloads, tokenize strings, test strict
architecture loaders, mmap mutable files, race concurrent sessions, or audit
SIMD/syscall unsafe boundaries. These need separate targets/reviews/tests.
The standard library is prebuilt rather than rebuilt under the sanitizer.
The current workflow is x86-64 only. Bounded campaigns reduce risk and can find
defects; absence of a crash does not close every M8 safety or release gate.

## Recorded local campaign

The [local x86-64 report](qualification/gguf-parser-fuzz-x86_64.json) records
6,801,312 runs in 181 seconds, exit code 0, no detected failures and 283 MB peak
observed RSS. The final instrumentation counters were `cov=746`, `ft=3066`;
these are not line-coverage percentages. All 38 fresh seeds were separately
checked through the release inspection CLI: 32 valid files accepted and six
malformed files rejected. The report pins the parent commit, dirty source-file
hashes, separate lockfile, harness, seed generator, workflow, binary, compiler,
CPU, campaign command and [compressed raw log](qualification/gguf-parser-fuzz-x86_64.log.gz).
The separate [native x86-64 CI report](qualification/gguf-parser-fuzz-x86_64-ci.json)
records run `47372542107` on commit `bafbcf8`: 8,690,613 inputs in 181 seconds,
successful job completion and matching source/lock fingerprints. The complete
[CI raw log](qualification/gguf-parser-fuzz-x86_64-ci.log.gz) and downloaded
artifact manifest are retained separately from the local campaign.
