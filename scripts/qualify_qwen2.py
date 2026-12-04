#!/usr/bin/env python3
"""Qualify the pinned trained Qwen2.5 Q8_0 checkpoint against pinned llama.cpp.

No downloads. Uses a derived F32 expansion only on the reference side. Full
vocabulary probabilities are renormalized in double precision on both sides;
raw reference probability mass/error are retained. Cache files are reused only
when executable/library/model/request descriptors match exactly.
"""
import argparse
import hashlib
import json
import math
import pathlib
import platform
from datetime import datetime, timezone
from qualify_llama import REFERENCE_REVISION, command
from qualify_quantized_llama import distribution, request, server, sha, source_sha256
MODEL_REVISION = '9217f5db79a29953eb74d5343926648285ec7e67'
MODEL_SHA256 = 'ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e'
EXPANDED_SHA256 = '7ca334b3cd2cd2a7ed120668d5b4ce9114e927a234806d486ba7db253b092210'
VOCABULARY = 151936
TOLERANCE = 2e-5
TEXTS = ['Hello', 'The capital of France is', '2 + 2 =']

def cached(path, descriptor, produce):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['descriptor'] == descriptor:
            return saved['result']
    value = produce()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(descriptor=descriptor, result=value)))
    temporary.replace(path)
    return value

def rust(args, ids):
    fields = dict(line.split(': ', 1) for line in command(str(args.rust_example.resolve()), str(args.model.resolve()), ','.join(map(str, ids)), '8', '256', '2048').splitlines())
    result = {k: json.loads(v) for k,v in fields.items()}
    if result['weight_payload_bytes'] != 669763072 or result['bias_operations_in_last_chunk'] != 72:
        raise AssertionError('unexpected retained payload or bias execution count')
    if len(result['prefill_last_logits']) != VOCABULARY or not all(math.isfinite(x) for x in result['prefill_last_logits']):
        raise AssertionError('nonfinite or missing full-vocabulary logits')
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['model', 'expanded-model', 'reference-source', 'server', 'rust-example', 'work-dir', 'output']:
        parser.add_argument('--'+name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    if sha(args.model) != MODEL_SHA256:
        parser.error('Q8 model hash differs from the pinned official checkpoint')
    if command('git', '-C', str(args.reference_source), 'rev-parse', 'HEAD') != REFERENCE_REVISION or command('git', '-C', str(args.reference_source), 'status', '--porcelain'):
        parser.error('reference must be clean at the pinned revision')
    if sha(args.expanded_model) != EXPANDED_SHA256:
        parser.error('F32 expansion hash differs from the pinned quantizer output')
    source_hash = source_sha256()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    libraries = {p.name: sha(p) for p in sorted(args.server.parent.glob('*.so'))}
    reference_identity = dict(server_sha256=sha(args.server), shared_libraries=libraries,
        server_helper_sha256=sha(pathlib.Path(__file__).with_name('qualify_quantized_llama.py')),
        revision=REFERENCE_REVISION, context=256, threads=1, batch=8, ubatch=8, cache_k='f32', cache_v='f32', flash_attention=False)
    rust_identity = dict(binary_sha256=sha(args.rust_example), model_sha256=MODEL_SHA256, context=256, budget_mib=2048, new_tokens=8)
    results = {}
    for mode, model in [('expanded-f32', args.expanded_model), ('native-q8', args.model)]:
        identity = dict(**reference_identity, model_sha256=sha(model))
        records = []
        with server(args.server, model, args.work_dir / f'{mode}.log', startup_timeout=180,
                    extra_args=['--batch-size', '8', '--ubatch-size', '8']) as (url, props, invocation):
            for index, text in enumerate(TEXTS):
                ids = request(url, '/tokenize', dict(content=text, add_special=True, parse_special=False))['tokens']
                actual = cached(args.work_dir / f'rust-{index}.json', dict(**rust_identity, prompt=ids), lambda: rust(args, ids))
                body = dict(prompt=ids, n_predict=1, temperature=-1, seed=0, repeat_penalty=1, top_k=0, top_p=1, min_p=0,
                    return_tokens=True, n_probs=VOCABULARY, cache_prompt=False, post_sampling_probs=False)
                response = cached(args.work_dir / f'{mode}-probabilities-{index}.json', dict(**identity, request=body), lambda: request(url, '/completion', body))
                probabilities = response.get('completion_probabilities', response.get('probs'))[0]['top_logprobs']
                if len(probabilities) != VOCABULARY or {p['id'] for p in probabilities} != set(range(VOCABULARY)):
                    raise AssertionError('all vocabulary probabilities are required')
                raw = {p['id']: math.exp(p['logprob']) for p in probabilities}
                mass = math.fsum(raw.values())
                if not math.isfinite(mass) or mass <= 0:
                    raise AssertionError('invalid reference probability mass')
                normalized = {id: p/mass for id,p in raw.items()}
                ours = distribution(actual['prefill_last_logits'])
                error = max(abs(ours[id]-normalized[id]) for id in raw)
                raw_error = max(abs(ours[id]-raw[id]) for id in raw)
                greedy_body = dict(body, n_predict=8, n_probs=0)
                greedy = cached(args.work_dir / f'{mode}-greedy-{index}.json', dict(**identity, request=greedy_body), lambda: request(url, '/completion', greedy_body))
                matches = actual['generated_ids'] == greedy['tokens']
                if mode == 'expanded-f32' and (error > TOLERANCE or not matches):
                    raise AssertionError(f'expanded reference mismatch at {text!r}: error={error}, greedy={matches}')
                records.append(dict(text=text, prompt=ids, generated_ids=actual['generated_ids'], reference_ids=greedy['tokens'],
                    exact_greedy_match=matches, full_vocabulary=VOCABULARY, reference_probability_mass=mass,
                    raw_probability_absolute_error=raw_error, normalized_probability_absolute_error=error,
                    rust_logit_sha256=hashlib.sha256(json.dumps(actual['prefill_last_logits']).encode()).hexdigest(),
                    weight_payload_bytes=actual['weight_payload_bytes'], bias_operations=actual['bias_operations_in_last_chunk']))
                print(f'{mode}: {text!r}, normalized error {error:.8g}, raw mass {mass:.9g}, greedy match {matches}', flush=True)
        results[mode] = dict(identity=identity, reference_build_info=props['build_info'], invocation=invocation, records=records)
    if source_hash != source_sha256():
        raise AssertionError('Rust source changed during qualification')
    if reference_identity['shared_libraries'] != {p.name: sha(p) for p in sorted(args.server.parent.glob('*.so'))}:
        raise AssertionError('reference libraries changed during qualification')
    report = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(), model_repository='Qwen/Qwen2.5-0.5B-Instruct-GGUF',
        model_revision=MODEL_REVISION, model_sha256=MODEL_SHA256, expanded_model_sha256=sha(args.expanded_model),
        rust_source_sha256=source_hash, rust_git_commit=command('git', 'rev-parse', 'HEAD'), rust_git_dirty=bool(command('git','status','--porcelain')),
        rust_binary_sha256=sha(args.rust_example), qualification_script_sha256=sha(pathlib.Path(__file__)),
        server_helper_sha256=sha(pathlib.Path(__file__).with_name('qualify_quantized_llama.py')),
        rustc=command('rustc','-Vv'), platform=platform.platform(), cpu=json.loads(command('lscpu','--json')),
        probability_absolute_tolerance=TOLERANCE,
        probability_method='Full-vocabulary distributions normalized using double precision on both sides. Reference HTTP logprobs use float cumulative softmax; original mass and unnormalized error retained. No entries omitted.',
        reference_quantizer_sha256=sha(args.server.parent / 'llama-quantize'),
        reference_expansion='pinned llama-quantize --allow-requantize Q8_MODEL EXPANDED_MODEL F32 1',
        native_q8_acceptance='Descriptive measurement only; reference quantizes activations, while Rust retains F32 activations. No probability or universal greedy parity gate.',
        scope='Trained Qwen2.5-0.5B Q8_0 token-ID inference, 3 prompts x 8 greedy tokens, full vocabulary next-token comparisons. Local x86-64 only. Does not qualify Qwen tokenizer/chat templates, other checkpoints, quality/perplexity or performance.', results=results)
    args.output.write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
