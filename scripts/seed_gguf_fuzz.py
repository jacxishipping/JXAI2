#!/usr/bin/env python3
"""Generate small deterministic v2/v3 GGUF seeds, including deep valid paths."""
import argparse
import pathlib
import struct


def string(value):
    encoded = value.encode()
    return struct.pack('<Q', len(encoded)) + encoded


def fixture(version, metadata=(), tensors=()):
    data = b'GGUF' + struct.pack('<IQQ', version, len(tensors), len(metadata))
    for key, tag, value in metadata:
        data += string(key) + struct.pack('<I', tag) + value
    offset = 0
    payload = b''
    for index, (tag, width, block_bytes) in enumerate(tensors):
        data += string(f'weight_{index}') + struct.pack('<IQIQ', 1, width, tag, offset)
        part = b'\0' * block_bytes
        offset += (len(part) + 31) // 32 * 32
        payload += part + b'\0' * (-len(part) % 32)
    return data + b'\0' * (-len(data) % 32) + payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=pathlib.Path, default=pathlib.Path('fuzz/corpus/gguf'))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    values = [(tag, b'\0' * size) for tag, size in [(0, 1), (1, 1), (2, 2), (3, 2),
              (4, 4), (5, 4), (6, 4), (7, 1), (10, 8), (11, 8), (12, 8)]]
    values += [(8, string('llama')), (9, struct.pack('<IQ', 8, 2) + string('a') + string('b'))]
    nested = struct.pack('<IQ', 0, 2) + b'\0\1'
    for _ in range(7):
        nested = struct.pack('<IQ', 9, 1) + nested
    values.append((9, nested))
    types = [(0, 32, 128), (1, 32, 64), (2, 32, 18), (8, 32, 34),
             (24, 32, 32), (25, 32, 64), (26, 32, 128), (27, 32, 256),
             (28, 32, 256), (30, 32, 64)]
    seeds = {}
    for version in [2, 3]:
        seeds[f'v{version}-empty'] = fixture(version)
        seeds[f'v{version}-metadata'] = fixture(version, [(f'key_{i}', tag, value) for i, (tag, value) in enumerate(values)])
        for tag, width, size in types:
            seeds[f'v{version}-tensor-{tag}'] = fixture(version, tensors=[(tag, width, size)])
        seeds[f'v{version}-all-tensors'] = fixture(version, tensors=types)
        for alignment in [8, 24, 64]:
            seeds[f'v{version}-alignment-{alignment}'] = fixture(version, [
                ('general.alignment', 4, struct.pack('<I', alignment))])
        seeds[f'duplicate-key-v{version}'] = fixture(version, [
            ('general.name', 8, string('first')), ('general.name', 8, string('second'))])
        seeds[f'bad-alignment-v{version}'] = fixture(version, [
            ('general.alignment', 4, struct.pack('<I', 0))])
    # Huge counts/lengths and truncated deep-valid prefixes start rejection paths.
    seeds['huge-counts'] = b'GGUF' + struct.pack('<IQQ', 3, (1 << 64) - 1, (1 << 64) - 1)
    seeds['truncated'] = seeds['v3-metadata'][:-33]
    for name, data in seeds.items():
        (args.directory / name).write_bytes(data)
    print(f'Wrote {len(seeds)} GGUF seed files')


if __name__ == '__main__':
    main()
