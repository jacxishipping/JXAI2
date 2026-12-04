# Locked dependency advisory qualification

The [recorded advisory audit](qualification/dependency-audit.json) pins both
checked-in lockfiles, scanner executable and the clean RustSec advisory database
revision `8dd68b7c17215d78c6e099d5b13e1443128276df` (updated December 4, 2026).
`cargo-audit 0.22.1` parsed all 1597 advisories and reported no known
vulnerabilities or informational warnings:

| Audited lockfile | Scanner dependency count | Vulnerabilities | Warnings | Raw report |
|---|---|---|---|---|
| Inference workspace, including build/dev tools | 96 | 0 | 0 | [workspace JSON](qualification/dependency-audit-workspace.json) |
| Separate fuzz test workspace | 19 | 0 | 0 | [fuzz JSON](qualification/dependency-audit-fuzz.json) |

The scan has no severity threshold, advisory ignores, CPU filter or OS filter.
It includes the new runtime SHA256 dependency and the separately locked
libFuzzer build graph. The second scan uses `--no-fetch`; its raw database
commit fields are null, so the evidence index records the shared clean snapshot
used by both invocations. The complete lockfile hashes prevent interpreting a
historical clean scan as evidence for a changed dependency graph.

## Reproduction and recurring gate

```sh
cargo install cargo-audit --version 0.22.1 --locked
cargo audit --db target/advisory-db --file Cargo.lock --deny warnings --json
git -C target/advisory-db rev-parse HEAD
cargo audit --db target/advisory-db --no-fetch --file fuzz/Cargo.lock --deny warnings --json
```

Fetching a current database may produce a newer snapshot and different findings.
For an exact historical replay, use the recorded database revision in a clean
checkout and `--no-fetch` for both scans. Do not pass `--stale` for the recurring
qualification. The scanner is a development tool, not a runtime dependency.
The pinned version runs on the project's Rust 1.85 toolchain and supports the
current database's CVSS 4 records; older scanner versions may fail to parse it.

The [advisory workflow](../.github/workflows/dependency-audit.yml) runs on lockfile
or workflow changes, pull requests, manual dispatch and weekly. It fetches the
database once, audits both graphs against the same snapshot, fails on
vulnerabilities or warnings and retains input/tool/database fingerprints and
JSON reports even on failure. Database/network/parser failures fail the job;
they are not clean audit results. There are no suppressed advisories.

## Qualification limits

This is known-advisory matching, not a source-code review or memory-safety proof.
It does not audit an upstream converter's C++ dependency tree, downloaded model
licenses, the optional Python reference environment, unpublished vulnerabilities,
or the correctness of dependency unsafe implementations. Root library license
selection and independent unsafe/source review remain release work. A clean
scan has the scope and date recorded above; it cannot close the whole M8 audit
or M9 release acceptance by itself.
