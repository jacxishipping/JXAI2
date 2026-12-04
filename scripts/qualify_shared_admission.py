#!/usr/bin/env python3
"""Qualify real shared payload admission for the four pinned tiny formats."""
import argparse
import json
import pathlib
import platform
from datetime import datetime, timezone

from qualify_llama import command
from qualify_quantized_llama import sha, source_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['files', 'rust-example', 'output']:
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    catalogue_path = root / 'docs/compatibility.json'
    entries = [e for e in json.loads(catalogue_path.read_text())['checkpoints']
               if e['id'].startswith('stories260k-')]
    if len(entries) != 4:
        raise AssertionError('expected exactly four pinned tiny formats')
    paths = json.loads(args.files.read_text())
    source = source_sha256()
    binary = sha(args.rust_example)
    catalogue_sha = sha(catalogue_path)
    manifest_sha = sha(args.files)
    records = []
    for entry in entries:
        path = pathlib.Path(paths[entry['id']]).resolve()
        if path.stat().st_size != entry['file_len'] or sha(path) != entry['sha256']:
            raise AssertionError('input identity differs from pinned catalogue')
        invocation = [str(args.rust_example.resolve()), entry['id'], str(path)]
        result = json.loads(command(*invocation))
        if result['checkpoint_id'] != entry['id'] or len(result['cases']) != 20:
            raise AssertionError('incomplete admission qualification')
        for case in result['cases']:
            expected_accepted = case['requests'] - int(case['one_byte_short'])
            if case['accepted'] != expected_accepted:
                raise AssertionError('exact-cap/one-byte-short acceptance mismatch')
            if not case['exact_direct_logits'] or not case['released_after_results_drop']:
                raise AssertionError('logit or lifecycle check missing')
        if sha(path) != entry['sha256']:
            raise AssertionError('input changed during execution')
        records.append(dict(checkpoint_id=entry['id'], model_sha256=entry['sha256'],
                            invocation=invocation, result=result))
        print('PASS ' + entry['id'], flush=True)
    if (source != source_sha256() or binary != sha(args.rust_example)
            or catalogue_sha != sha(catalogue_path) or manifest_sha != sha(args.files)):
        raise AssertionError('qualification inputs changed during execution')
    report = dict(
        schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
        rust_source_sha256=source, rust_git_commit=command('git', 'rev-parse', 'HEAD'),
        rust_git_dirty=bool(command('git', 'status', '--porcelain')),
        rust_example_sha256=binary, catalogue_sha256=catalogue_sha,
        files_manifest_sha256=manifest_sha,
        qualification_script_sha256=sha(pathlib.Path(__file__)),
        rustc=command('rustc', '-Vv'), machine=platform.machine(), platform=platform.platform(),
        scope='Four pinned tiny checkpoint formats; 80 real admission cases. Exact caps, '
              'one-byte-short rejection, direct-logit equality, cross-pool deduplication '
              'and complete release after results outlive workers. Payload accounting '
              'only; no timing, RSS, arbitrary-model or NUMA-locality claim.',
        records=records,
    )
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
