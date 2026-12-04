#!/usr/bin/env python3
"""Capture original Llama SPM tokenizer vectors through the pinned public C API."""
import argparse
import hashlib
import json
import pathlib
import random
import subprocess
from qualify_llama import MODEL_SHA256, REFERENCE_REVISION, command

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def linked_libraries(binary):
    libraries = {}
    for line in command('ldd', str(binary.resolve())).splitlines():
        if '=>' in line and ('libllama' in line or 'libggml' in line):
            path = pathlib.Path(line.split('=>', 1)[1].split()[0])
            libraries[path.name] = sha(path)
    if not libraries:
        raise AssertionError('no linked pinned reference libraries found')
    return libraries

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['model', 'reference-source', 'reference-binary', 'output']:
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    if sha(args.model) != MODEL_SHA256:
        parser.error('model differs from pinned stories260K')
    if command('git', '-C', str(args.reference_source), 'rev-parse', 'HEAD') != REFERENCE_REVISION or command('git', '-C', str(args.reference_source), 'status', '--porcelain'):
        parser.error('reference must be clean at the pinned revision')
    texts = ['', 'a', 'hello', 'hello world', 'Once upon a time', ' hello', '  hello  ', '\t\n\r ',
             'a\0b', '<s>', '</s>', '<unk>', '<s>hello</s>', '<0x20>', 'é', 'e\u0301',
             '你好世界', 'مرحبا', '🏳️‍🌈', '👩\u200d💻', '▁', 'a▁b', '\u00a0\u2003', '\ufffd', '\U0010ffff',
             'ababa'*64, ' '*256, '\n'*128, 'xyz'*128]
    rng = random.Random(20261204)
    alphabet = 'abcdeABCDE0123 !?.,\t\r\n\0é你好🌍▁\u0301\u200d'
    texts += [''.join(rng.choice(alphabet) for _ in range(rng.randrange(1, 180))) for _ in range(128)]
    for _ in range(64):
        code = rng.randrange(0x110000)
        if not 0xd800 <= code <= 0xdfff:
            texts.append(chr(code))
    requests = [dict(text=text, add_bos=bos, add_eos=eos, skip_special=skip)
                for text in texts for bos, eos, skip in [(False, False, False), (True, False, True), (True, True, False), (False, True, True)]]
    decode_requests = [dict(ids=[id], skip_special=skip) for id in range(512) for skip in [False, True]]
    decode_requests += [dict(ids=[b+3 for b in sequence]) for sequence in [[0,255,128], [240,159,140,141], [226,150,129], [32,97,32], []]]
    invocation = [str(args.reference_binary.resolve()), str(args.model.resolve())]
    process = subprocess.run(invocation, input='\n'.join(json.dumps(x, ensure_ascii=True) for x in [dict(vocab=True), *requests, *decode_requests])+'\n', text=True, capture_output=True, check=True)
    responses = [json.loads(line) for line in process.stdout.splitlines()]
    if len(responses) != len(requests) + len(decode_requests) + 1:
        raise AssertionError('missing reference records')
    # The driver may live outside the build directory; resolve its actual linked
    # reference libraries through ldd and retain their content hashes.
    libraries = linked_libraries(args.reference_binary)
    report = dict(schema_version=1, reference_revision=REFERENCE_REVISION, model_sha256=sha(args.model),
        reference_binary_sha256=sha(args.reference_binary), reference_libraries=libraries,
        driver_sha256=sha(pathlib.Path(__file__).with_name('tokenizer_reference.cpp')),
        generator_sha256=sha(pathlib.Path(__file__)), invocation=invocation,
        scope='Original llama tokenizer, parse_special=false; explicit BOS/EOS insertion; remove_special=false; valid UTF-8 input including embedded NUL; skip_special controls rendering.',
        tokens=responses[0]['tokens'], cases=[dict(**request, **response) for request, response in zip(requests, responses[1:1+len(requests)])],
        decode_cases=[dict(**request, **response) for request, response in zip(decode_requests, responses[1+len(requests):])])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=True, separators=(',', ':'))+'\n')
    print(f'Captured {len(report["tokens"])} vocabulary entries and {len(requests)} encode / {len(decode_requests)} decode cases')

if __name__ == '__main__':
    main()
