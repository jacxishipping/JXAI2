# Source packaging and release reproduction

The 1.0.0 source SDK is accepted and published at tag `v1.0.0`, exact commit
`bac79680ae7049f9cc230726d975fe25ef29f07e`. Its qualification bundle and
[publication evidence](qualification/v1.0.0-release.json) establish acceptance;
the workspace version string alone did not. This procedure prepares a verifiable **source snapshot**,
which is a prerequisite for release artifacts,
not a substitute for [milestone acceptance](MILESTONE_ACCEPTANCE.md), licensing,
an API freeze or a qualified release candidate.

## Create the source artifact

Use Python 3.11+ and Git from a checkout of the exact candidate commit. The
packager defaults to `HEAD`; pass `--revision` to select another full commit SHA.
It packages committed bytes, never uncommitted edits or files from `target/`.

```sh
python3 scripts/package_snapshot.py --output-directory target/source-package
cd target/source-package
sha256sum --check SHA256SUMS
```

The directory must not already exist, preserving previous evidence. Outputs are
`JXAI2-COMMIT-source.tar.gz`, `SHA256SUMS` and `manifest.json`. The manifest records
the exact commit/time, workspace version, compiler pin, source fingerprint,
packager hash, archive/tar hashes, tracked file count, license metadata and
publishing setting. It does not bundle downloaded models, datasets, installed
toolchains, reference binaries or build caches.

Before writing, the packager checks archive membership and every file against
the commit's Git blob identity, including executable flags and symlink kinds.
It rejects missing/extra/duplicate/traversing entries and submodules requiring
separate packaging. Git's archive timestamp derives from the commit, and gzip's
timestamp is fixed at zero. Global/system attributes are disabled; any remaining
attribute-driven omission causes verification to fail. The Git version is
recorded. The resulting source/archive hashes can be compared across invocations;
byte-identical source packaging must be verified, not inferred from this recipe.

The [source reproduction workflow](../.github/workflows/source-reproduction.yml)
creates the package twice and requires identical complete output directories,
checks the archive checksum, then extracts outside the checkout and rebuilds the
workspace/API HTML plus the runtime doctests without Git metadata. It retains
commit-named source and API-HTML CI artifacts. These are candidate evidence,
not a stable release or durable published documentation site. The actual workflow
result must be observed; having this configuration is not a passing run.

## Rebuild the library and tools

After checksum verification, inspect the archive before extracting into an empty
directory. It contains a single commit-named root. From that extracted root,
install the pinned compiler using rustup and run:

```sh
rustup show active-toolchain
cargo check --workspace --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --workspace --release --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked
cargo build --release -p rci-runtime --example registered-generate --locked
```

The source workspace includes path dependencies and Cargo.lock; build at its
root rather than copying a single crate directory. Cargo initially needs access
to pinned registry dependencies; an offline build requires a separately verified
cache/vendor bundle. Model/reference qualification needs the separately pinned
assets and tools documented in each report. Default tests alone skip the eight
trained-model integration regressions and the additional seven-artifact
intermediate library test. Rustdoc's SDK guide is inside `rci-runtime` so
the documentation include also works in a crate source package.

The source tar has no `.git` directory. Benchmark Git fields may therefore be
unknown; the manifest's commit and the compiled Rust source fingerprint establish
source identity. Benchmark reports also include build/host/input/model details.
Do not relabel a report from an extracted archive as if Git metadata had been
observed. Build paths, compiler/linker/OS libraries and embedded provenance can
affect executable bytes; this procedure does **not** claim bitwise-reproducible
native binaries across environments.

## Publication gate

Keep `publish = false` for the source SDK: individual registry packages are not
part of this distribution. Release qualification must approve the exact candidate
before publishing its versioned source and documentation assets.
The owner approved Apache-2.0 on 2026-12-04; the root `LICENSE` and all package
metadata now record that decision. Model/dataset/reference licenses remain
separate; source packaging grants no extra rights in those assets.

Before publication, attach the qualified source archive/checksums, versioned API
HTML/support/known-limit documents and native build/qualification evidence to the
chosen release. Record the final version/commit, public-API migration review and
every remaining check's disposition. Publication must be verified at the actual
destination; a locally generated archive or CI artifact is not a published stable
release. Individual crates.io packaging would additionally require versioned
internal dependencies and packaging verification; the current path-only workspace
is consumed as a pinned source SDK, not independently published crates.

## Executed evidence

Licensed source snapshot `5d5a5a4` passed native workflow `47420633981`, including
byte-identical duplicate packages, checksum verification and extracted-source
check/release-build/runtime-doctest/warning-denying API HTML generation outside
Git. Both commit-named source and API-HTML artifacts exist. The downloaded source
archive was additionally checked against every committed blob/mode (421 files),
its source fingerprint, archive/tar hashes and inherited Apache-2.0 metadata.
The [native evidence index](qualification/source-reproduction-native-ci.json)
retains job/step outcomes, artifact identities and the byte-identical manifest.

A separate [local clean extracted-source report](qualification/source-reproduction-local.json)
for historical snapshot `0809501` retains all four successful command logs as
compressed evidence. That snapshot predates the owner-approved license commit;
its original null-license manifest remains historical rather than being relabelled.
Neither check proves the final release candidate, other platforms' build products,
all model regressions, bitwise native binary identity or stable publication.


## Accepted version 1 artifacts

Source reproduction run `47434817441` at the accepted `bac7968` release passed
independent duplicate packaging, checksums and extracted-source rebuild/API HTML
generation. The downloaded archive additionally matches all 493 tracked Git
blobs/kinds/executable modes and source fingerprint
`dfb1a7b98acbde076080d94b2e6e7a392b88ed5db32f5d13a5365e8ba4818094`.
The published `v1.0.0` release supplies that archive, original source manifest,
versioned API HTML ZIP, full qualification tarball and `SHA256SUMS`. Every asset
was downloaded from the published destination and checked byte-for-byte.
The tagged source's pre-publication preparation notes are supplemented by its
final release qualification bundle and publication record, not retroactively rewritten.
