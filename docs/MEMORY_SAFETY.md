# Memory-safety qualification and focused unsafe review

The [local evidence index](qualification/memory-safety-local.json) records 77
native kernel/memory tests and doctests under AddressSanitizer and 25 portable
tests/doctests under Miri on Linux x86-64. Each total includes one compile-fail
ownership contract. Compressed raw logs, compiler/interpreter/runtime hashes,
flags, source fingerprint and harness corrections are retained. No ASan, leak or
undefined-behavior failure was reported in the passing phases.

These are bounded executed checks, not proof over every input, schedule,
dependency, CPU or foreign interface. The production compiler remains pinned
Rust 1.85.0. Qualification uses the separate pinned `nightly-2025-03-01` toolchain
(Miri `0.1.0`, commit `2874876243`); it does not change the workspace toolchain.

## AddressSanitizer scope

The native phases run every `rci-kernels` and `rci-memory` library/integration
test, then their doctests, with:

```text
RUSTFLAGS=-Zsanitizer=address -Cdebug-assertions=yes -Coverflow-checks=yes
RUSTDOCFLAGS=<same flags>
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
PROPTEST_CASES=64
```

The target is explicit so host build scripts/procedural macros are not linked
against instrumented target artifacts. The **prebuilt standard library is not
instrumented**. Differential/tail/guard tests exercise available native SIMD
paths and scalar fallbacks; unavailable optional instructions are not forced.
This is not ThreadSanitizer or a check of arbitrary backing-file mutation.

All 73 native tests passed locally. The initial subsequent doctest link failed
because rustdoc lacked the sanitizer flags; the four doctests passed in their
own corrected invocation. The evidence index describes that split rather than
claiming the original whole command exited successfully. The new runner and CI
set both flag variables before either phase.

## ThreadSanitizer scope

The [local TSan report](qualification/thread-safety-local.json) and
[evidence index](qualification/thread-safety-local-index.json) record **37 passed
tests**: fifteen internal pool/admission/startup/failure tests, thirteen graph/
decoder-pool integration tests and nine KV-block ownership/attention tests.
All selected tests ran; none failed or were ignored. Compressed complete logs,
compiler/source/script identities and a post-test CPU snapshot are retained.
The local source patch records the then-uncommitted Rustdoc integration guide
inclusion against its exact base commit; numerical runtime code was unchanged.

The command rebuilds the standard library with `-Zbuild-std`, uses an explicit
native x86-64 target, and sets:

```text
RUSTFLAGS=-Zsanitizer=thread -Cdebug-assertions=yes -Coverflow-checks=yes
TSAN_OPTIONS=halt_on_error=1
PROPTEST_CASES=64
```

Coverage includes actual multi-threaded shared-owner registration/release,
atomic caps, panic cleanup, queue cancellation, abandoned/retained results,
cross-pool admission and disjoint block leases. This does not enumerate all
schedules, instrument foreign OS/kernel implementations, qualify ARM64 TSan or
prove general race freedom. No suppressions or ignore lists are used.

Reproduce with the pinned nightly and `rust-src` installed:

```sh
python3 scripts/qualify_memory_safety.py --mode tsan \
  --output-directory target/thread-safety
```

The memory-safety workflow now adds the same native x86-64 phase, rebuilding std
and retaining reports/logs. Run `47419574806` at `3bdd6b3` passed all four jobs:
both native ASan jobs, Miri and TSan. The complete 37-test TSan report and
compressed logs are retained in the [native evidence index](qualification/thread-safety-native-ci.json).
The recorder rejects TSan warnings/fatal diagnostics even if successful test
summaries appear in the log.

The separate [UBSan option probe](qualification/ubsan-support-probe.log) records
that this pinned nightly rejects `-Zsanitizer=undefined` as unsupported. This is
a tool limitation, **not a UBSan pass**. Address/leak checks, overflow/debug
checks, Miri and TSan retain their distinct scopes. No claim is made about every
other compiler's sanitizer capabilities.

## Miri scope

The interpreter phases cover:

| Phase | Passed tests/doctests | Scope |
|---|---:|---|
| Tensor | 19 | Shapes, spans, alignment, strided views, mutation, owned capacity and lifetime contracts |
| Arena | 2 | Disjoint live allocations, failure cursor and arbitrary subslice alignment |
| Workspace | 2 | Zero initialization, movement/alignment, padding budgets and invalid requests |
| Concurrent blocks | 2 | Independent sequence data, disjoint layer leases and complete recycling |

Host isolation remains enabled. Only `PROPTEST_CASES=8` and
`PROPTEST_DISABLE_FAILURE_PERSISTENCE=1` are forwarded into the interpreter,
avoiding host filesystem persistence in the property harness. Default Miri
aliasing, race and leak checks remain enabled. This bounded property run
supplements the larger native property tests; it does not replace them.

Miri does **not** execute native SIMD intrinsics, file mappings or NUMA syscalls
in this qualification. Those require separate native contracts/tests. The first
aggregate recorder incorrectly expected three matching concurrent block tests;
the two test subprocesses actually passed. The minimum is corrected to two;
the local index is explicitly curated from passing subprocess logs, and the
new workflow validates the corrected runner end to end.

The corrected runner subsequently passed all three jobs in native CI run
`47407836417` at `ead0a15`: **77 ASan tests/doctests on each x86-64 and ARM64 host,
and all 25 Miri tests/doctests**. The [native CI index](qualification/memory-safety-native-ci.json)
retains successful job results, byte-identical generated reports, CPU evidence
and hashes of the compressed raw phase logs. These reports identify the same
Rust source fingerprint as the local safety evidence. This is actual complete
recorder execution, independent of the local postprocessing corrections above.

## Explicit unsafe boundary review

The [source-pinned review](qualification/unsafe-review.json) inventories all
currently explicit production unsafe sites under `crates/`: 17 unsafe blocks
and 11 unsafe function declarations in five files. Four additional blocks are
test-only calls to the mapping constructor. The review examined:

- The public mapping precondition: immutable/nontruncated regular-file backing
  through all borrows, bounded lengths, empty-file behavior, checked byte ranges
  and owned unmapping. A read-only file handle alone does not meet the contract.
- The four NUMA syscall blocks: Linux C ABI widths, initialized aligned masks
  and scalar outputs, current-thread policy, synchronous pointer validity,
  bounded anonymous pages and documented policy read-back failure behavior.
- Both safe SIMD entry paths: semantic/layout validation, process CPU/OS feature
  checks, exclusive outputs, checked shape products and fixed tile bounds.
- All private AVX2/NEON functions: vector guards and unaligned loads, checked
  scalar tails, matrix offsets, initialized packed/sum padding and no escaped
  pointers/shared mutable kernel state. Packed depth is at most 64, with at most
  four rows; vector buffers are fixed for the corresponding lane count.

No critical defect was identified within that reviewed scope. This is a focused
author review, **not an independent human audit**. Called memmap2 mapping/anonymous
mapping/drop/Send-Sync and rustix affinity interfaces were partially traced with
source hashes. Complete dependency implementations, generated expansions, other
OS backends and unrelated dependency APIs have not been audited. The separate
[dependency advisory scan](DEPENDENCY_AUDIT.md) is not source review.

## Reproduce and extend

```sh
rustup toolchain install nightly-2025-03-01 --profile minimal \
  --component miri --component rust-src
python3 scripts/qualify_memory_safety.py --mode asan \
  --output-directory target/safety-asan-evidence
python3 scripts/qualify_memory_safety.py --mode miri \
  --output-directory target/safety-miri-evidence
```

`--phases` permits named independent phases for recovery without rerunning
completed phases. Missing/failed/ignored harness results, sanitizer diagnostics,
unexpectedly small test counts, nonzero exits and changed source inputs reject
qualification. Reports retain every invocation, controlled environment setting,
compiler identity, source/script/log hash and count. The report parser has
regressions against empty, failing, ignored and sanitizer-error logs.

`.github/workflows/memory-safety.yml` runs ASan on native x86-64 and ARM64 and
Miri on x86-64 on relevant changes, weekly and on demand. It retains logs/reports
even after failures. Adding that workflow is not a claim that its new jobs have
already passed; the recorded successful run above supplies that evidence.
Broader sanitizer/race campaigns, dependency/independent audit,
performance regression tracking and API/release review remain separate M8 gates.
