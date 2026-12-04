#!/usr/bin/env python3
"""Prepare the exact public checkpoint corpus; reject every length/hash mismatch.

Python standard library only. Download four revision-pinned public files and
derive three tiny variants with the caller's pinned llama-quantize executable.
Existing files are verified, never silently replaced. No credentials are used.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
import urllib.parse
import urllib.request


ROOT = pathlib.Path(__file__).resolve().parent.parent
REFERENCE_REVISION = '59b716523f1ba73be12a9f0f51eb4c072b7fa523'


def verify(path, entry):
    if path.stat().st_size != entry['file_len']:
        raise ValueError(f'{entry["id"]}: unexpected file length')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != entry['sha256']:
        raise ValueError(f'{entry["id"]}: SHA256 mismatch')


def download(url, path, entry):
    """Bound actual bytes independently of optional/untrusted HTTP headers."""
    if path.exists():
        verify(path, entry)
        return
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.partial', dir=path.parent)
    temporary = pathlib.Path(name)
    try:
        with os.fdopen(fd, 'wb') as output, urllib.request.urlopen(url, timeout=120) as response:
            remaining = entry['file_len']
            while remaining:
                chunk = response.read(min(1 << 20, remaining))
                if not chunk:
                    raise ValueError(f'{entry["id"]}: truncated download')
                output.write(chunk)
                remaining -= len(chunk)
            if response.read(1):
                raise ValueError(f'{entry["id"]}: oversized download')
        verify(temporary, entry)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(directory, quantizer):
    entries = json.loads((ROOT / 'docs/compatibility.json').read_text())['checkpoints']
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    records = []
    for entry in entries:
        path = directory / entry['file_name_hint']
        invocation = None
        url = None
        if entry['derivation'] is None:
            remote_path = ('tinyllamas/' if entry['id'] == 'stories260k-f32' else '') + entry['file_name_hint']
            url = ('https://huggingface.co/' + entry['repository'] + '/resolve/'
                   + entry['repository_revision'] + '/' + urllib.parse.quote(remote_path, safe='/'))
            download(url, path, entry)
        elif not path.exists():
            # These are the only derivations qualified by the catalogue. Do not
            # turn descriptive catalogue strings into executable shell input.
            formats = {'stories260k-q4_0-f32down': 'Q4_0',
                       'stories260k-q8_0-f32down': 'Q8_0', 'stories260k-bf16': 'BF16'}
            format_name = formats[entry['id']]
            overrides = [] if format_name == 'BF16' else ['--tensor-type', 'ffn_down=f32']
            fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.gguf', dir=directory)
            os.close(fd)
            temporary = pathlib.Path(name)
            try:
                invocation = [str(quantizer), '--pure', *overrides, paths['stories260k-f32'],
                              str(temporary), format_name, '1']
                with (directory / (entry['id'] + '.quantize.log')).open('w') as log:
                    subprocess.run(invocation, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)
                verify(temporary, entry)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        verify(path, entry)
        paths[entry['id']] = str(path.resolve())
        records.append(dict(id=entry['id'], sha256=entry['sha256'], file_len=entry['file_len'],
                            url=url, conversion_invocation=invocation))
        print('VERIFIED ' + entry['id'], flush=True)
    # Publish only after every artifact passes. Never emit a partial manifest.
    (directory / 'files.json').write_text(json.dumps(paths, indent=2) + '\n')
    (directory / 'preparation.json').write_text(json.dumps(dict(
        schema_version=1, reference_revision=REFERENCE_REVISION,
        scope='Exact corpus preparation; conversion binary provenance must be supplied by the caller. '
              'A matching output SHA is mandatory on every host.', records=records), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=pathlib.Path, required=True)
    parser.add_argument('--quantizer', type=pathlib.Path, required=True)
    args = parser.parse_args()
    prepare(args.directory.resolve(), args.quantizer.resolve())


if __name__ == '__main__':
    main()
