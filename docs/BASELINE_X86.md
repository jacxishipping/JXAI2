# Baseline x86 CPU/OS qualification

The original M3/test-plan baseline requirement needs more than selecting a scalar
registry on an AVX-capable host. The [new workflow](../.github/workflows/baseline-x86.yml)
tests a Linux guest whose configured x86 CPU has no AVX/FMA/AVX2/AVX-512, while
requiring **KVM hardware acceleration**. It cannot fall back to TCG/instruction
emulation. Run `47428508232` at `1bc68e859d009b614d72c647b76b6bcda6931df3`
passed: **360 tests passed, zero failed, nine large-file ignores**, across 75
test-executable invocations including the explicit trained FP32 regression.
The [retained report/index](qualification/baseline-x86-native-ci.json) includes
the complete compressed serial log and host CPU identity. QMP confirmed KVM
enabled/present; the isolated AVX instruction actually trapped with SIGILL.
This closes the baseline execution gate for the recorded CPU/OS profile.

## Evidence required from a successful run

1. Read/write access to a real `/dev/kvm` character device, with host CPU evidence.
2. QMP `query-kvm` reports both `present: true` and `enabled: true` before resuming
   the paused guest. QEMU uses only `-accel kvm`, with a Westmere CPU profile.
3. An isolated C subprocess verifies the guest's CPUID excludes the named features
   and deliberately executes a YMM AVX instruction. Its parent requires **SIGILL**,
   not normal completion. The qualification probe is never linked into the SDK.
4. The actual Rust hardware inspector independently reports all named advanced
   features unusable. The automatic registry executes dot product 14 with
   `scalar.f32.dot`; its AVX2 candidates must be ineligible.
5. Every compiled default workspace library/integration/bin test executable runs
   in the guest. The expected executable count comes from Cargo's JSON artifact
   stream, not a manually selected small subset. Every requested test must finish
   successfully; missing summaries/commands fail. At least 300 tests must pass,
   with no failed tests and no more than the current nine large-file ignores.
6. The exact SHA-verified stories260K FP32 regression then runs explicitly despite
   being ignored in the default harness. It checks three prompts, chunk sizes
   1/2/16 and reference/online/block-backed decoder variants against pinned greedy
   continuations. The other large-file ignores remain explicitly unexecuted here;
   both ordinary native jobs cover the seven-file corpus separately.

Guest CPU instructions execute with KVM acceleration. The declared configuration
is a **hardware-accelerated virtual CPU/OS baseline**, not a separately sourced
bare-metal Westmere processor, proof about historical CPU errata or a performance
measurement. The guest is an isolated minimal Linux/initramfs environment using
the recorded kernel and statically linked GNU test binaries. It is not a claim
that every Linux distribution or kernel version is supported.

GitHub documents hardware acceleration for Linux hosted runners, but generic
nested virtualization is not guaranteed. A missing/inaccessible KVM device,
failed initialization or absent proof remains a failed/unverified check. No
software substitute is relabelled as native execution.

## Build and retention

`qualify_baseline_kvm.py` builds from a clean committed tree with the pinned Rust
compiler, explicit `x86_64-unknown-linux-gnu`, `-Ctarget-feature=+crt-static` and
development debuginfo disabled to bound guest-image size. Debug/overflow checks
remain the normal development settings. ELF program headers must contain no
dynamic interpreter. The source tree is staged at its actual compilation path,
preserving runtime fixture/document references and auxiliary benchmark CLI paths.
The source and probe/driver hashes must remain unchanged through preparation.

The initramfs uses the Linux `newc` format, including console/null device entries
encoded without creating host device nodes. No host filesystem is shared with
the guest and networking is disabled. The kernel/initramfs hashes, all executable
hashes, build commands, compiler/flags, exact model identity, QEMU command/version,
confirmed KVM status, CPUID/ISA probe, hardware/dispatch JSON and complete serial
test log are retained. A timeout, boot error, missing marker or false ISA observation
cannot create a passing report.

The three local harness tests exercise archive headers/devices and rejection of
missing commands, wrong hardware/dispatch, an instruction that failed to trap,
insufficient coverage, extra ignores and failed summaries. The C probe also
compiles statically and correctly rejects the current AVX-capable local host
before attempting its child. **This is harness validation, not a baseline pass.**

## Reproduce

Use a disposable Linux x86-64 host with actual KVM access, QEMU, an appropriate
Linux kernel, static BusyBox, a C compiler/static libc and the pinned Rust compiler.
The workflow shows its exact disposable-host setup and verified model acquisition.

```sh
python3 scripts/qualify_baseline_kvm.py \
  --kernel /path/to/vmlinuz --busybox /path/to/static-busybox \
  --model /path/to/exact/stories260K.gguf \
  --work-directory target/new-baseline-work \
  --output-directory target/new-baseline-evidence
```

Both directories must be new. If an independent boot-stage issue occurs after
preparation, preserve the failed evidence and reuse the immutable prepared kernel/
initramfs instead of repeating the completed build:

```sh
python3 scripts/qualify_baseline_kvm.py \
  --prepared target/new-baseline-work/prepared.json \
  --output-directory target/new-boot-evidence
```

The reused inputs must still match their recorded hashes. A driver correction is
separately identified in the new report. Do not rerun passing stages merely to
obtain another favorable result or claim a passing guest before its report exists.

Primary tool/platform contracts:
[QEMU CPU models](https://www.qemu.org/docs/master/system/qemu-cpu-models.html),
[QEMU invocation/KVM](https://www.qemu.org/docs/master/system/invocation.html),
[GitHub hardware-acceleration announcement](https://github.blog/changelog/2024-04-02-github-actions-hardware-accelerated-android-virtualization-now-available/),
[hosted-runner nested-virtualization limitation](https://docs.github.com/en/actions/concepts/runners/github-hosted-runners).


## Accepted version 1 run

The accepted source `bac7968` repeated this gate successfully in run `47434817617`:
360 passed, zero failed, nine large-file ignores, actual KVM/SIGILL/scalar proof.
Its complete report/console/build metadata are retained in the published
qualification bundle indexed by [publication evidence](qualification/v1.0.0-release.json).
The earlier `1bc68e8` evidence above remains attributed to that original run.
