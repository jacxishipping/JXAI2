"""Package already verified evidence; never approve missing CI or overwrite assets."""
from pathlib import Path
import gzip,hashlib,io,json,tarfile
ROOT=Path(__file__).resolve().parent
q=json.loads((ROOT/'qualification.json').read_text())
assert q['status']=='qualified_for_publication_with_documented_limits'
assert len(json.loads((ROOT/'ci-inventory.json').read_text())['workflows'])==8
text='''# Version 1.0.0 exact-source qualification

This bundle retains exact-commit CI evidence and the final pre-publication author/engineering review. Start with qualification.json, ci-inventory.json, source-review.json and source-artifact-verification.json. Each workflow directory contains GitHub run/job/artifact metadata, the complete job-log ZIP and original artifact ZIPs. Artifact ZIP digests were checked against GitHub metadata before use. The verifier checks the retained model/identity/log/hash/count and API/performance decisions; it is not an independent audit.

The source SDK contains docs/MILESTONE_ACCEPTANCE.md mapping every original M0–M9 exit to a demo, report and limitations. That document was captured before final candidate acceptance; this exact-commit bundle supplies the subsequently observed outcomes. It does not claim nonexistent intermediate release tags. All native/checkpoint/source/API/safety/fuzz/advisory gates passed. Every noisy performance case retains its actual inconclusive status and explicit disposition.

TEST_PLAN acceptance coverage:

| IDs | Direct evidence |
|---|---|
| AT-001/002 | Successful Linux x86-64/AArch64 check, Clippy, workspace tests, release build and docs jobs in ci/jobs.json and complete logs |
| AT-003/004 | Real hardware/dispatch benchmark metadata and baseline-x86 artifacts: KVM enabled/present, no AVX CPUID/OS use, actual AVX SIGILL, scalar automatic execution and 360 passed tests |
| AT-005–008 | Native GGUF parser fixture/property tests plus parser-fuzz full bounded ASan campaign; exact input hashes and complete logs retained |
| AT-009/010 | Native checked tensor metadata/view property tests; Miri tensor/arena/workspace ownership checks, bounds/alignment tests |
| AT-011/012 | Native scalar f64 differential, AVX2/NEON SIMD/tail/guard tests and kernel benchmark/dispatch artifacts |
| AT-013–015 | Exact pinned Q4/Q8 block fixtures, quantized GEMM tolerance tests, retained quantized decoder/checkpoint tests; historical measured quality report with explicit scope |
| AT-016/017 | Native eligibility/fallback tests, actual runtime selected-kernel reports and no-AVX automatic scalar run; unsupported profiles reject |
| AT-018–020 | Strict loader/tensor mapping/registry tests; seven identity-checked trained files, eight native integration harnesses and selected intermediate/reference comparisons on each host |
| AT-021 | KV/cache unit/stress tests and all-seven-file actual GGUF header/reset/zero-cache/exact-repeat-full-logit checks in trained intermediates.log |
| AT-022/023 | Native exact-cap/below-cap/failure/cancellation/session tests, 80 trained shared-admission cases per host, TSan pool/block tests and Miri blocks |
| AT-024 | Concurrent 1/2/4-worker exact-output tests and previously published named-model closed-batch scaling/tail-latency reports; no steady-state SLA claim |
| AT-025 | Native source/build/CPU/affinity/input/dispatch/raw-sample benchmark artifacts, independently recomputed performance decisions and versioned reproduction instructions |

No multi-node host was available; that original exit is conditional and remains unqualified. Optional AVX-512/SVE implementations and unsupported platforms/models are not silently included. Historical numerical/quality/optimization evidence is not relabelled as rerun. Source differences and unchanged reviewed unsafe-module hashes are retained. qualification.json lists all remaining support/measurement limits.

To rerun the retained-evidence verifier, use Python 3.11+ from the root of a clean Git checkout of the exact release commit and run the unpacked bundle's verify.py. It checks recorded evidence; it does not repeat the original CI/model/sanitizer campaigns. SDK rebuilds from the source archive do not need Git.

Publication itself is verified separately from this pre-publication qualification. The accepted v1.0.0 tag and release assets activate the documented stable Rust source contract. Registry crates are not published. Reproduce the SDK from its separately supplied source archive and manifest; build caches, downloaded models and external reference environments are excluded.
'''
(ROOT/'README.md').write_text(text)
# Retain the full reviewed diff, making evidence reuse inspectable.
import subprocess
(ROOT/'source-change-review.patch').write_bytes(subprocess.check_output(['git','diff','65a1b91fcafa10f26baf4d13ea12f2a05c4141dc',q['commit'],'--','crates','Cargo.toml','Cargo.lock','fuzz/Cargo.lock']))
# Capture every evidence byte except mutable collection progress/output assets.
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and 'assets' not in p.relative_to(ROOT).parts and '__pycache__' not in p.relative_to(ROOT).parts and p.suffix!='.partial' and p.name not in ('collect.log','native-watch.log','SHA256SUMS'))
checks=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files)
(ROOT/'SHA256SUMS').write_text(checks)
files.append(ROOT/'SHA256SUMS')
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w',format=tarfile.PAX_FORMAT) as tar:
 for p in sorted(files):
  data=p.read_bytes();info=tarfile.TarInfo('JXAI2-1.0.0-qualification/'+p.relative_to(ROOT).as_posix())
  info.size=len(data);info.mode=0o644;info.mtime=0;tar.addfile(info,io.BytesIO(data))
out=ROOT/'assets/JXAI2-1.0.0-qualification.tar.gz'
with out.open('xb') as f: f.write(gzip.compress(buffer.getvalue(),mtime=0))
assets=ROOT/'assets'
(assets/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(assets.iterdir()) if p.is_file()))
print('Prepared',len(files),'evidence files and',len(list(assets.iterdir())),'release assets')
