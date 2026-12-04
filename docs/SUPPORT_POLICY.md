# Version 1 support and distribution contract

This contract applies to the accepted `v1.0.0` source SDK and subsequent compatible
1.x releases. It becomes effective with publication of that tag's qualification
record, not merely a workspace version change. The exact supported configurations
are the versioned [support matrix](SUPPORT_MATRIX.md) and schema-2
[checkpoint catalogue](compatibility.json) shipped in that release.

## Distribution and integration

The release contains the complete Cargo workspace, Apache-2.0 license, lockfile,
integration examples, source/qualification documents and checksums. Download and
verify the source archive, then use local path dependencies or pin the release's
full Git commit. Keep workspace crates together: their internal dependencies are
paths. `rci-runtime` is the application library; the two reserved empty crates do
not provide a hidden facade or scheduler. Individual crates.io packages are not
published or promised. `publish = false` prevents accidental partial publication.

Versioned generated API HTML is published as a downloadable release asset; unpack
it and open `rci_runtime/index.html`. This is the published API documentation, not
a promise of a docs.rs package or a continuously hosted documentation service.
The release also includes the source support/limitations documents and a permanent
qualification bundle, rather than depending solely on expiring CI artifacts.
The [reproduction guide](RELEASE_REPRODUCTION.md) explains source identity,
dependencies and the limits of binary reproducibility.

## Qualified environment

The initial supported OS is Linux, targeting `x86_64-unknown-linux-gnu` and
`aarch64-unknown-linux-gnu`, with Rust **1.85.0** as the tested minimum compiler.
Native CI exercises the recorded Ubuntu 24.04 environments. x86 baseline execution
is separately verified in the recorded KVM no-AVX CPU/OS profile; AVX2 and NEON
paths have native differential evidence. These are tested configurations, not a
claim about every Linux distribution, historical CPU erratum, future compiler or
unqualified instruction set. AVX-512/SVE kernels, other operating systems, stable
foreign ABI, GPU execution and arbitrary model-family conversions are excluded.

The support matrix distinguishes synthetic format coverage from seven exact
trained artifacts and two qualified text-tokenizer profiles. Strict validation
and explicit errors continue to govern all other inputs. External model licenses,
downloads and reference tools are separate from SDK distribution. Models are not
bundled, and compatible artifact IDs cannot be retargeted.

## Maintenance and compatibility

The latest published 1.x minor is the maintained line. Fixes are issued there;
older minor/patch releases are not independently maintained. There is no fixed
support term, guaranteed response time, commercial SLA or promise to backport to
unmaintained releases. Support policy changes must be documented in release notes.

The [API/versioning policy](API_POLICY.md) governs source compatibility, exhaustive
types, errors, MSRV, numerical and ownership semantics. Incompatible Rust API
changes require a major release. Compatible additions use minor versions; fixes
use patch versions. An MSRV increase requires a minor release and explicit notice.
The public API snapshots and semantic checkpoint ledger are review gates, not
substitutes for native tests or semantic review.

Report reproducible problems through repository issues, including the exact
release/commit, target/compiler, dispatch report, supported checkpoint ID and
bounded reproduction. Do not attach private model data or credentials. For a
potential vulnerability, use GitHub's private vulnerability reporting if enabled;
otherwise request a private contact without publishing exploit details. The
project does not claim a staffed security response service.

## Known limits carried into version 1

Quantized weights use scalar direct block compute and FP32 activations, not
llama.cpp's native quantized activation arithmetic. Greedy generation is the only
sampling policy. Mistral/Gemma have token-ID qualification, not tokenizer/chat
qualification. Multi-node NUMA locality is unverified; memory admission is scoped
payload accounting rather than an RSS cap. Worker batch formation is not fused
batched inference. Published throughput/tail-latency measurements describe their
named workloads and do not establish a serving SLA or universal performance gain.
The detailed matrix and each qualification report preserve further boundaries.
