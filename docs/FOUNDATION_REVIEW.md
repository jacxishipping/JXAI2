# Foundation integration review — Sprint 01 Day 9

Reviewed on 2026-12-03 against the working tree following `71f9862`.

## Finding and correction

Nested GGUF arrays reserved their full capacity before descendants were counted
against the metadata value budget. Each ancestor could retain unfilled slots,
so several nested allocations could exceed the intended aggregate slot budget.
The parser now counts requested array slots globally against `max_values` before
allocation. It also checks the minimum encoded payload by element type, with
checked multiplication, before reserving. Regression tests exercise aggregate
reservations and truncated typed payloads. Structured property tests use exactly
the value budget needed by each valid generated tree, checking that legitimate
nested arrays still parse.

The limit bounds requested slots, not exact allocated bytes or RSS. Enum sizes,
allocator rounding, metadata maps and directory bookkeeping still add overhead.
Custom limits deliberately authorize larger allocations.

## Integration and crate boundaries

The new `rci-gguf` integration test uses development-only dependencies on memory,
tensor and kernels; the production parser dependency remains serde alone. It
reads a bounded owned file snapshot, parses that snapshot, extracts checked FP32
ranges, decodes little-endian floats and reverses GGUF dimensions explicitly.
Validated views then execute GEMV through the registry and verify both numerical
output and the reported scalar implementation. File-budget, truncated-payload
and undersized-view failures are also exercised. No production model loader or
architecture execution is introduced. All new code is safe Rust.

## Unsafe and dependency review

The sole production unsafe block remains the call to memmap2 in
`rci-memory/src/mapping.rs`. The public constructor is unsafe and documents the
caller's obligation to prevent all backing-file mutation/truncation until the
mapping and its borrows expire. File kind/length/resource limits are checked;
only shared bounded byte slices escape. Mapping ownership handles file-handle
closure; no typed pointer alignment or optional instruction is involved. Tests
cover private immutable files, empty mappings, preload, ranges and handle close.
This is an author review, not an independent unsafe-code audit.

Workspace and arena allocation arithmetic is checked before slicing. Arena
allocation splits exclusive slices and exposes no reset while returned slices
live. Failed allocations preserve the cursor. Owned reads detach later parsing
and range consumption from subsequent file mutations; consistency during the
initial read remains the caller's concern.

`cargo tree --workspace --locked --edges normal` and full Cargo metadata were
reviewed. There are 83 locked external packages including development and target
packages; all declare a license or license file, and none declares an MSRV above
1.85. No new external package/version was added in Day 9. Integration dependencies
are development-only. This metadata review is not a vulnerability scan or an
audit of dependency implementations. Repository licensing remains unresolved;
publishing is disabled.

## Verification and remaining gaps

On Linux x86-64 with pinned Rust 1.85.0, formatting, strict all-target Clippy,
workspace tests (78 tests and six doctests), release build, warning-free docs and
all-target AArch64 cross-compilation passed. Three parser properties ran 10,000
cases each: random bytes, mutated valid directories and structured nested arrays.
These 30,000 generated cases supplement deterministic regression tests; they
are not a coverage-guided or sustained fuzzing campaign.

Native x86-64 and AArch64 CI, including tests and Criterion smoke, passed for
`71f9862`: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47184109619).
Day 9 changes were subsequently pushed as `18000ca`; native Linux x86-64
and AArch64 CI both passed: [workflow run](https://github.com/jacxishipping/JXAI2/actions/runs/47204680604).
Miri is unavailable on the pinned stable toolchain. Sanitizers, coverage-guided
fuzzing and independent unsafe review remain unverified. No further critical
failure was identified within this review's scope.

Reproduce the larger parser property run with:

```sh
PROPTEST_CASES=10000 cargo test -p rci-gguf --test parser --locked
```

The subsequent [Sprint 01 report](SPRINT_01_REPORT.md) records Day 10 interface
review, clean-checkout qualification, retained baselines and milestone scope.
