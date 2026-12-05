#!/usr/bin/env python3
"""Run bounded pinned-nightly Miri, AddressSanitizer or ThreadSanitizer checks.

Requires nightly-2025-03-01; Miri additionally needs its miri/rust-src components.
Prebuilt standard libraries are not ASan-instrumented. Miri intentionally covers
portable tensor/workspace/block ownership, not SIMD or foreign mapping/NUMA ABI.
TSan rebuilds std and covers native pool/decoder-pool/block ownership tests.
"""
import argparse
import json
import os
import pathlib
import platform
import re
import subprocess
import time
from datetime import datetime, timezone

from qualify_llama import command
from qualify_quantized_llama import sha, source_sha256

TOOLCHAIN = 'nightly-2025-03-01'
SANITIZER_FLAGS = '-Zsanitizer=address -Cdebug-assertions=yes -Coverflow-checks=yes'
MIRI_FLAGS = ('-Zmiri-env-forward=PROPTEST_DISABLE_FAILURE_PERSISTENCE '
              '-Zmiri-env-forward=PROPTEST_CASES')


def counts(log):
    totals = re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored', log)
    if (not totals or 'test result: FAILED.' in log
            or any(message in log for message in ('ERROR: AddressSanitizer', 'ERROR: LeakSanitizer',
                                                  'WARNING: ThreadSanitizer', 'FATAL: ThreadSanitizer'))):
        raise ValueError('missing/failed test result in qualification log')
    passed, failed, ignored = (sum(int(row[i]) for row in totals) for i in range(3))
    if failed or ignored:
        raise ValueError('unexpected failed/ignored qualification tests')
    return dict(passed=passed, failed=failed, ignored=ignored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['miri', 'asan', 'tsan'], required=True)
    parser.add_argument('--output-directory', type=pathlib.Path, required=True)
    parser.add_argument('--phases', nargs='+', help='Run only named independent phases; default all')
    args = parser.parse_args()
    target = {'x86_64': 'x86_64-unknown-linux-gnu', 'aarch64': 'aarch64-unknown-linux-gnu'}.get(platform.machine())
    if platform.system() != 'Linux' or target is None:
        parser.error('qualification supports native Linux x86_64/aarch64 only')
    root = pathlib.Path(__file__).resolve().parent.parent
    args.output_directory.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    settings = dict(RUSTUP_TOOLCHAIN=TOOLCHAIN)
    cargo = ['cargo', '+' + TOOLCHAIN]
    if args.mode == 'miri':
        settings.update(MIRIFLAGS=MIRI_FLAGS, PROPTEST_CASES='8', PROPTEST_DISABLE_FAILURE_PERSISTENCE='1')
        phases = {
            'tensor': (cargo+['miri', 'test', '-p', 'rci-tensor', '--locked'], 19),
            'arena': (cargo+['miri', 'test', '-p', 'rci-memory', '--test', 'foundations', '--locked', 'arena_'], 2),
            'workspace': (cargo+['miri', 'test', '-p', 'rci-memory', '--test', 'foundations', '--locked', 'workspace'], 2),
            'blocks': (cargo+['miri', 'test', '-p', 'rci-attention', '--test', 'blocks', '--locked', 'concurrent_'], 2),
        }
    elif args.mode == 'tsan':
        if target != 'x86_64-unknown-linux-gnu':
            parser.error('TSan qualification currently covers native Linux x86_64 only')
        settings.update(RUSTFLAGS='-Zsanitizer=thread -Cdebug-assertions=yes -Coverflow-checks=yes',
                        TSAN_OPTIONS='halt_on_error=1', PROPTEST_CASES='64')
        common = cargo+['test', '-Zbuild-std', '--target', target, '--locked']
        phases = {
            'pool-unit': (common+['-p', 'rci-runtime', '--lib', 'pool::tests::'], 15),
            'pool-integration': (common+['-p', 'rci-runtime', '--test', 'pool', '--test', 'decoder_pool'], 13),
            'blocks': (common+['-p', 'rci-attention', '--test', 'blocks'], 7),
        }
    else:
        settings.update(RUSTFLAGS=SANITIZER_FLAGS, RUSTDOCFLAGS=SANITIZER_FLAGS,
                        ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', PROPTEST_CASES='64')
        common = ['-p', 'rci-kernels', '-p', 'rci-memory', '--target', target, '--locked']
        phases = {'native': (cargo+['test', '--lib', '--tests', *common], 73),
                  'docs': (cargo+['test', '--doc', *common], 4),
                  'quantized': (cargo+['test', '--lib', '--tests', '-p', 'rci-quant', '--target', target, '--locked'], 15),
                  'quantized-decoder': (cargo+['test', '-p', 'rci-runtime', '--test', 'quantized_decoder', '--target', target, '--locked'], 5)}
    selected = args.phases or list(phases)
    if len(set(selected)) != len(selected) or any(name not in phases for name in selected):
        parser.error('phases must be unique names supported by the selected mode')
    environment.update(settings)
    environment.setdefault('CARGO_TARGET_DIR', str(root / 'target' / ('safety-' + args.mode)))
    environment.setdefault('XDG_CACHE_HOME', str(root / 'target/safety-cache'))
    settings.update({key: environment[key] for key in ['CARGO_TARGET_DIR', 'XDG_CACHE_HOME']})
    pinned = [pathlib.Path(__file__), root/'scripts/qualify_quantized_llama.py', root/'scripts/qualify_llama.py']
    hashes = {str(path.relative_to(root)): sha(path) for path in pinned}
    source = source_sha256()
    records = []
    for name in selected:
        invocation, minimum = phases[name]
        path = args.output_directory / (name + '.log')
        started = time.monotonic()
        with path.open('w') as output:
            result = subprocess.run(invocation, cwd=root, env=environment, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} failed ({result.returncode}); see {path}')
        summary = counts(path.read_text())
        if summary['passed'] < minimum:
            raise ValueError(f'{name}: unexpectedly few tests: {summary}')
        records.append(dict(phase=name, invocation=invocation, exit_code=0,
                            log=path.name, log_sha256=sha(path), elapsed_seconds=time.monotonic()-started,
                            **summary))
        print(f'PASS {args.mode}/{name}: {summary["passed"]} tests/doctests', flush=True)
    if source != source_sha256() or hashes != {str(path.relative_to(root)): sha(path) for path in pinned}:
        raise ValueError('qualification source changed during execution')
    report = dict(schema_version=1, mode=args.mode, measured_at_utc=datetime.now(timezone.utc).isoformat(),
                  rust_source_sha256=source, git_commit=command('git', 'rev-parse', 'HEAD'),
                  git_dirty=bool(command('git', 'status', '--porcelain')), target=target,
                  rustc=command('rustc', '+'+TOOLCHAIN, '-Vv'), script_sha256=hashes,
                  environment=settings, records=records,
                  scope=__doc__.strip())
    if args.mode == 'miri':
        report['miri'] = command('cargo', '+'+TOOLCHAIN, 'miri', '--version')
    (args.output_directory/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
