# Performance regression tracking

The [native tracking workflow](../.github/workflows/performance.yml) compares two
revisions on the **same** Linux x86-64 or AArch64 runner. It implements the
[benchmark protocol's](../BENCHMARK_PROTOCOL.md#11-regression-policy) investigation
threshold of more than 5%. This is a descriptive regression screen, not evidence
of universal speed or a substitute for model-level qualification.

## Workload and evidence

Both revisions build `rci-bench`'s `compare-packed-gemm` example in release mode
with the candidate's pinned compiler. Each process measures the same 15 named
FP32 GEMM shapes, deterministic input hashes and three entry scopes: original
SIMD, packed SIMD and automatic registry dispatch. Each scope has ten warmups
and fifty retained samples. The executable checks bitwise agreement between
these paths and records actual kernel eligibility/selection. Existing scalar/f64
differential tests in ordinary native CI remain the numerical reference gate.

The tracker executes four process rounds per revision in alternating order:
baseline/candidate, candidate/baseline, baseline/candidate, candidate/baseline.
It retains all eight complete JSON reports and stderr files, an invocation/hash
index, binary/script/source fingerprints, compiler settings, host identity,
affinity, runtime feature usability and raw timings. CPU identity may be the ARM
implementer/part/revision tuple when `/proc/cpuinfo` has no marketing model name.

Comparison rejects missing/duplicate/reordered workloads, changed input hashes,
changed output checksums, invalid/nonfinite/nonpositive samples, incorrect
reported medians, ineligible dispatch, unavailable selected ISA, changed builds
within a revision or mismatched host/build/timing scopes. Source fingerprints
must match each binary's compiled fingerprint before measurement, and sources
and binary hashes must remain unchanged through completion. Different kernel
IDs between revisions are recorded, allowing intentional dispatch changes to
be measured. Changing numerical checksum or measurement schema requires explicit
review/adaptation; it cannot silently generate a comparable result.

## Decisions

Each shape/scope has a candidate/baseline ratio of the medians of its four
process-round medians. All raw observations remain available; none are excluded.

| Condition | Result |
|---|---|
| Either revision's `(max round median - min round median) / median`, or any invocation's `MAD / median`, exceeds 5% | `inconclusive_noise` |
| Median ratio exceeds 1.05, and every paired round ratio exceeds 1.05, without the above noise | `investigate_regression` |
| Median ratio exceeds 1.05 but paired rounds disagree | `inconclusive_rounds` |
| Otherwise, with no excessive noise | `no_regression_observed` |

Any investigation result exits nonzero. Any inconclusive case makes the overall
report inconclusive unless another case already requires investigation. The
workflow emits a warning and visible job-summary table for inconclusive results;
a successful command in that situation **does not qualify a release's performance**.
Invalid evidence or a failed executable also fails the workflow.

Investigate a flagged slowdown before accepting a performance change. For noisy
or inconsistent results, retain that run and repeat on a quieter, controlled host;
do not select the fastest rerun or replace the original evidence. These heuristic
dispersion checks are not confidence intervals. Shared-host scheduling/frequency
effects can remain even when the checks are satisfied.

## Reproduce

Use two checkouts of this repository, with the same Rust compiler and build flags.
Both revisions must contain the current 15-shape/schema-1 example; an older or
incompatible harness fails rather than silently reducing coverage.

```sh
(cd /path/to/baseline && cargo build --release -p rci-bench --example compare-packed-gemm --locked)
(cd /path/to/candidate && cargo build --release -p rci-bench --example compare-packed-gemm --locked)
python3 scripts/track_performance.py \
  --baseline-root /path/to/baseline --candidate-root /path/to/candidate \
  --baseline-binary /path/to/baseline/target/release/examples/compare-packed-gemm \
  --candidate-binary /path/to/candidate/target/release/examples/compare-packed-gemm \
  --output-directory /path/to/new-empty-evidence-directory
python3 -m unittest discover -s scripts -p test_track_performance.py
```

Push runs compare the previous branch SHA; pull requests compare the base SHA to
the checked-out merge candidate. New-branch/manual runs default to the candidate
parent; manual dispatch may specify a full baseline commit SHA. Both exact build
commits are in the result. Each platform is compared only against its own baseline
processes on that runner; no cross-CPU ratio or historical hosted-runner timing
comparison is treated as a regression decision.

The current PR's base `7f18843` predates the packed benchmark entirely. PR run
`47420117317` consequently failed at baseline build with “no example target”; it
produced no timing observations or regression decision. The workflow now handles
this introduction explicitly: **only for a PR base missing that example**, it uses
the reviewed bootstrap SHA in `.github/performance-baseline.txt` (`f9d034a`).
That snapshot has the current 15-shape harness and both native correctness/model
qualification. The job emits a warning and retains `baseline-selection.json` with
the requested PR base, actual selected baseline and reason, alongside the actual
build identities. This does **not** compare the new implementation to the old PR
base, replace the named M5 initial-baseline/llama.cpp reports, select a baseline
by favorable timings or silently accept an incompatible report. Existing but
incompatible harnesses and explicitly requested manual baselines still fail
closed. Updating the bootstrap requires a reviewed change with native evidence.

## Initial validation and limits

The local [A/A control report](qualification/performance-tracking-control.json)
compares the identical release binary on both sides at source fingerprint
`2eb0a101bb57be8d10e45360a73ead62a71cdebd278866c87034bf234891f026`.
It classified 43 of 45 shape/scope measurements as no regression observed, two
as noise-inconclusive and none as investigation. This checks actual orchestration
and illustrates the noise policy; it is **not a before/after optimization result**.
The eight byte-preserving compressed JSON reports are retained alongside the
index; decompress and verify the original hashes recorded by the index.

Seven policy tests cover repeatable slowdown, the exact 5% boundary, improvement,
between/within-process noise, round disagreement, mismatched host/flags/affinity,
corrupt inputs/checksums/medians/samples, unavailable ISA and missing coverage.
Native run `47413800063` at `f0ccb12` completed both platform jobs successfully.
The [retained index](qualification/performance-native-ci.json) pins byte-identical
comparison reports and all sixteen compressed raw invocation reports. ARM64 had
45/45 measurements with no regression observed. x86-64 had sixteen such
measurements and 29 noise-inconclusive measurements. Neither platform flagged
investigation; the x86 result remains **inconclusive**, despite workflow success.
Baseline `f9d034a` and candidate `f0ccb12` have the same Rust source fingerprint;
this is native orchestration/noise evidence, not an optimization claim.

The screen covers FP32 GEMM only. Model prefill, quantized compute, generation,
memory and concurrency changes still require their named before/after reports;
the existing [packed-GEMM model comparison](PACKED_GEMM.md),
[chunked prefill](CHUNKED_PREFILL.md) and [decoder scaling](DECODER_POOL.md) retain
their own workload/scope limitations. No stable performance SLA, isolated host,
fixed frequency, broader model/type coverage or independent hardware replication
is claimed by a green screen.


## Version 1 acceptance disposition

Exact source `bac7968` passed workflow `47434817534` against parent `cbd00ad`.
Independent recomputation from every raw invocation reproduces all 45 case
decisions on each host: ARM has 45 no-regression-observed cases; x86 has 28 such
cases and 17 inconclusive noise cases. **Those 17 remain inconclusive.** No Rust
implementation changed between these revisions; only the SDK guide/version/release
metadata changed. The source release is accepted without a new speed or universal
no-regression claim, with no repeatable-regression trigger observed. The published
qualification bundle retains the raw data and explicit source-review disposition;
see [publication evidence](qualification/v1.0.0-release.json). The original named
optimization/llama.cpp reports remain separately scoped historical measurements.
