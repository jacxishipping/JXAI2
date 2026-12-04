#!/usr/bin/env python3
"""Qualify real GGUF text input and generation using pinned tokenizer/reference records.

Requires local artifacts from the existing FP32/Q4/Q8/BF16 qualification. No downloads.
"""
import argparse
import json
import pathlib
import subprocess
from datetime import datetime, timezone
from qualify_llama import MODEL_SHA256, REFERENCE_REVISION, command
from qualify_quantized_llama import sha, source_sha256
from generate_spm_fixtures import linked_libraries

def fields(binary, *args):
    output = command(str(binary.resolve()), *map(str, args))
    return {name: json.loads(value) for name, value in (line.split(': ', 1) for line in output.splitlines()) if name != 'generated_utf8'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['f32-model', 'q4-model', 'q8-model', 'bf16-model', 'rust-tokenize', 'rust-text', 'reference-binary', 'output']:
        parser.add_argument('--'+name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parent.parent
    source_hash = source_sha256()
    fixture_path = root / 'crates/rci-tokenizer/tests/fixtures/stories260k-spm.json'
    fixture = json.loads(fixture_path.read_text())
    if sha(args.reference_binary) != fixture['reference_binary_sha256']:
        parser.error('reference driver differs from the retained exhaustive fixture')
    if linked_libraries(args.reference_binary) != fixture['reference_libraries']:
        parser.error('linked reference libraries differ from fixture provenance')
    expected_paths = {name: root / 'docs/qualification' / file for name, file in [
        ('F32', 'stories260k-f32.json'), ('Q4_0', 'stories260k-quantized.json'),
        ('Q8_0', 'stories260k-quantized.json'), ('BF16', 'stories260k-bf16.json')]}
    texts = ['', 'Once upon', 'a little g', ' hello  ', '你好 🌍', '<s>hello</s>', 'é e\u0301', '\t\n\r ', '▁', 'ababa'*64]
    requests = [dict(text=text, add_bos=bos, add_eos=eos, skip_special=skip)
                for text in texts for bos, eos, skip in [(False, False, False), (True, False, True), (True, True, False)]]
    results = {}
    for name, model in [('F32', args.f32_model), ('Q4_0', args.q4_model), ('Q8_0', args.q8_model), ('BF16', args.bf16_model)]:
        expected = json.loads(expected_paths[name].read_text())
        if expected['reference_revision'] != REFERENCE_REVISION:
            raise AssertionError('checkpoint reference pin differs')
        if name == 'F32':
            model_hash, records = MODEL_SHA256, expected['records']
        else:
            expected = expected['results'][name]['expanded-f32']
            model_hash, records = expected['model_sha256'], expected['records']
        if sha(model) != model_hash:
            raise AssertionError(f'{name} model hash differs')
        native = subprocess.run([str(args.reference_binary.resolve()), str(model.resolve())],
            input='\n'.join(json.dumps(x) for x in requests)+'\n', text=True, capture_output=True, check=True)
        references = [json.loads(line) for line in native.stdout.splitlines()]
        if len(references) != len(requests):
            raise AssertionError('reference records missing')
        tokenize_cases = []
        for request, reference in zip(requests, references):
            actual = fields(args.rust_tokenize, model, request['text'], int(request['add_bos']), int(request['add_eos']), int(request['skip_special']))
            if actual != reference:
                raise AssertionError(f'tokenizer mismatch: {name} {request}')
            tokenize_cases.append(dict(request=request, **actual))
        generation_cases = []
        for text, record in zip(texts[:3], records):
            actual = fields(args.rust_text, model, text, 16)
            if actual['prompt_ids'] != record['prompt'] or actual['generated_ids'] != record['reference_ids']:
                raise AssertionError(f'text-generation mismatch: {name} {text}')
            decoded = subprocess.run([str(args.reference_binary.resolve()), str(model.resolve())],
                input=json.dumps(dict(ids=actual['generated_ids'], skip_special=True))+'\n', text=True, capture_output=True, check=True)
            reference_bytes = json.loads(decoded.stdout)['rendered_bytes']
            if actual['generated_bytes'] != reference_bytes:
                raise AssertionError('generation byte decoding mismatch')
            generation_cases.append(dict(text=text, **actual))
        results[name] = dict(model_sha256=model_hash, checkpoint_reference_sha256=sha(expected_paths[name]),
            tokenizer_cases=tokenize_cases, generation_cases=generation_cases)
        print(f'PASS {name}: {len(tokenize_cases)} real-GGUF tokenizer cases and 3 text-generation cases', flush=True)
    if linked_libraries(args.reference_binary) != fixture['reference_libraries']:
        raise AssertionError('linked reference libraries changed during qualification')
    if source_hash != source_sha256():
        raise AssertionError('workspace Rust source changed during qualification')
    report = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
        rust_source_sha256=source_hash, rust_git_commit=command('git', 'rev-parse', 'HEAD'),
        rust_git_dirty=bool(command('git', 'status', '--porcelain')), rust_tokenize_sha256=sha(args.rust_tokenize),
        rust_text_sha256=sha(args.rust_text), qualification_script_sha256=sha(pathlib.Path(__file__)),
        reference_revision=REFERENCE_REVISION, reference_fixture_sha256=sha(fixture_path),
        reference_binary_sha256=sha(args.reference_binary), reference_libraries=fixture['reference_libraries'],
        fixture_encode_cases=len(fixture['cases']), fixture_decode_cases=len(fixture['decode_cases']),
        scope='Original Llama SPM, pinned tiny stories260K vocabulary and four retained weight layouts, local x86-64. Does not qualify other tokenizers/checkpoints/chat templates or production performance.', results=results)
    args.output.write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
