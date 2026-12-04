# Contributing

Use the pinned toolchain in `rust-toolchain.toml`. From the repository root run:

```sh
cargo check --workspace --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --workspace --release --locked
cargo doc --workspace --no-deps --locked
```

CI runs these checks on native Linux x86-64 and AArch64 runners. Native runner
availability depends on repository access to GitHub hosted ARM runners; a queued
or unavailable runner is not a passing portability check. Cross-compilation alone
does not validate runtime behavior or performance.

Keep the core independent of HTTP servers, Python and mandatory C++ runtimes.
Add dependencies only when used, check their minimum Rust version, and commit
Cargo.lock changes. Preserve a correct scalar reference for optimized operations.
Validate arithmetic and input bounds; reject unsupported formats explicitly.
Record the selected kernel before making acceleration claims. Follow
BENCHMARK_PROTOCOL.md for performance reports.

## Unsafe code

Crate scaffolds deny unsafe code. When an audited implementation needs it, relax
that lint only within a narrow module; retain the workspace unsafe-operation and
Clippy documentation lints. Every unsafe block must describe pointer validity,
bounds, alignment, aliasing, CPU feature preconditions and thread safety (or why
an invariant does not apply). Safe wrappers must enforce these conditions.

Changes to unsafe code require review and relevant boundary tests. Use Miri and
sanitizers where applicable, and record checks that could not run. SIMD paths
must pass differential tests against scalar references on native hardware.

## Scope and licensing

The workspace is prepared for 1.0.0 source SDK qualification. Stable acceptance
requires its published tag and evidence, as described in the support policy.
Do not claim model or architecture support until its full path passes integration
tests. After acceptance, changes follow the API/versioning policy and snapshot
review gate. On 2026-12-04 the project owner approved Apache-2.0 for the repository;
the complete text is in [LICENSE](LICENSE), and all workspace packages inherit
that license metadata. Dependencies, model files, datasets and reference assets
retain their own licenses. Registry package publishing stays disabled for the
source SDK; versioned source/API assets require release qualification.
