#!/usr/bin/env python3
"""Verify the author's designated validation shard without storing its archive.

The complete 1.61 GB compressed archive is streamed and hashed; only data00.json
is retained. No archive paths are extracted into the filesystem. A cached shard
is reused only after its independently pinned length and SHA256 match.
"""
import argparse
import hashlib
import json
import pathlib
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone

REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
URL = ('https://huggingface.co/datasets/roneneldan/TinyStories/resolve/'
       + REVISION + '/TinyStories_all_data.tar.gz')
ARCHIVE_BYTES = 1608001638
ARCHIVE_SHA = '26cf7605aca15bc4ea6fa637256400d9d01317b28ed296172b2d1dd160cd7699'
SHARD_BYTES = 140424235
SHARD_SHA = 'f70e719a1dc8c4a0108cf88007abaff4665716d5191759a6c93200ba71b10074'


class CheckedReader:
    def __init__(self, raw, expected_size):
        self.raw = raw
        self.expected_size = expected_size
        self.size = 0
        self.digest = hashlib.sha256()

    def read(self, size):
        if size < 0:
            raise ValueError('unbounded archive read')
        data = self.raw.read(min(size, 1 << 20, self.expected_size - self.size + 1))
        self.size += len(data)
        if self.size > self.expected_size:
            raise ValueError('archive exceeds pinned length')
        self.digest.update(data)
        return data


def extract_verified(raw, destination, archive_bytes, archive_sha, shard_bytes, shard_sha):
    """Publish only after both complete archive and first sorted shard verify."""
    checked = CheckedReader(raw, archive_bytes)
    names = []
    selected = None
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        pending = pathlib.Path(temporary) / 'shard'
        with tarfile.open(fileobj=checked, mode='r|gz', bufsize=1 << 20) as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith('.json'):
                    continue
                names.append(member.name)
                if pathlib.PurePosixPath(member.name).name != 'data00.json':
                    continue
                if selected is not None or member.size != shard_bytes:
                    raise ValueError('unexpected/duplicate validation shard')
                selected = member.name
                digest = hashlib.sha256()
                size = 0
                with archive.extractfile(member) as source, pending.open('wb') as output:
                    while chunk := source.read(1 << 20):
                        size += len(chunk)
                        digest.update(chunk)
                        output.write(chunk)
                if size != shard_bytes or digest.hexdigest() != shard_sha:
                    raise ValueError('validation shard identity mismatch')
        # tar EOF can precede gzip/footer or trailing bytes; hash the entire file.
        while checked.read(1 << 20):
            pass
        if checked.size != archive_bytes or checked.digest.hexdigest() != archive_sha:
            raise ValueError('complete archive identity mismatch')
        if selected is None or sorted(names)[0] != selected:
            raise ValueError('validation shard is not the first sorted JSON file')
        pending.replace(destination)
    return dict(shard_count=len(names), sorted_first_shard=selected)


def verify_shard(path):
    if path.stat().st_size != SHARD_BYTES:
        raise ValueError('cached shard length differs; existing file preserved')
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != SHARD_SHA:
        raise ValueError('cached shard digest differs; existing file preserved')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    destination = args.directory / 'data00.json'
    if destination.exists():
        verify_shard(destination)
        details = dict(mode='verified_cached_shard')
    else:
        with urllib.request.urlopen(URL, timeout=120) as raw:
            details = extract_verified(raw, destination, ARCHIVE_BYTES, ARCHIVE_SHA,
                                       SHARD_BYTES, SHARD_SHA)
        details['mode'] = 'verified_complete_archive'
    report = dict(schema_version=1, prepared_at_utc=datetime.now(timezone.utc).isoformat(),
                  dataset='roneneldan/TinyStories', dataset_revision=REVISION, url=URL,
                  archive_bytes=ARCHIVE_BYTES, archive_sha256=ARCHIVE_SHA,
                  selected=dict(member='./data00.json', bytes=SHARD_BYTES, sha256=SHARD_SHA),
                  **details)
    (args.directory / 'verified-preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
