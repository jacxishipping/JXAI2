#!/usr/bin/env python3
"""Reproduce Q4/Q8/BF16 checkpoint numerical and toy-corpus quality qualification.

Uses trusted local pinned llama.cpp binaries; no downloads. Creates derived GGUF
files in --work-dir and starts/stops its own loopback reference server processes.
"""
import argparse
import contextlib
import hashlib
import json
import math
import pathlib
import platform
import socket
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from qualify_llama import MODEL_SHA256, REFERENCE_REVISION, command

PROMPTS = [[1], [1, 403, 407], [1, 261, 376, 298]]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def source_sha256():
    # Same framed source inventory as crates/rci-bench/build.rs. Capture before
    # execution too, so concurrent edits fail rather than misattribute a report.
    root = pathlib.Path(command('git', 'rev-parse', '--show-toplevel'))
    paths = [p for p in (root / 'crates').rglob('*') if p.is_file() and p.suffix in ['.rs', '.toml']]
    paths += [root / name for name in ['Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', '.cargo/config.toml', '.cargo/config'] if (root / name).is_file()]
    digest = hashlib.sha256()
    for path in sorted(paths):
        name = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        for value in [name, content]:
            digest.update(len(value).to_bytes(8, 'little'))
            digest.update(value)
    return digest.hexdigest()

def request(url, path, body=None):
    req = urllib.request.Request(url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)

@contextlib.contextmanager
def server(binary, model, log, startup_timeout=30, extra_args=(), context=256):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    args = [str(binary.resolve()), '--model', str(model.resolve()), '--host', '127.0.0.1',
            '--port', str(port), '--ctx-size', str(context), '--parallel', '1', '--threads', '1',
            '--threads-batch', '1', '--n-gpu-layers', '0', '--cache-type-k', 'f32',
            '--cache-type-v', 'f32', '--flash-attn', 'off', '--no-warmup', *extra_args]
    with log.open('w') as stream:
        process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + startup_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'reference server exited; see {log}')
                try:
                    props = request(url, '/props')
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f'reference startup timed out; see {log}')
                    time.sleep(0.1)
            if REFERENCE_REVISION[:7] not in props.get('build_info', ''):
                raise AssertionError('reference server build does not match pin')
            if pathlib.Path(props.get('model_path', '')).resolve() != model.resolve():
                raise AssertionError('reference model path mismatch')
            if props.get('default_generation_settings', {}).get('n_ctx') != context:
                raise AssertionError('reference context mismatch')
            yield url, props, args
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

def distribution(logits):
    maximum = max(logits)
    exponentials = [math.exp(x - maximum) for x in logits]
    total = sum(exponentials)
    return [x / total for x in exponentials]

def rows(binary, model, tokens):
    result = json.loads(command(str(binary.resolve()), str(model), ','.join(map(str, tokens))))
    if result['shape'] != [len(tokens), 512] or not all(math.isfinite(x) for x in result['logits']):
        raise AssertionError('invalid/nonfinite teacher-forced logits')
    return [result['logits'][i:i+512] for i in range(0, len(result['logits']), 512)], result['weight_payload_bytes']

def nll(logits, token):
    maximum = max(logits)
    return maximum + math.log(sum(math.exp(x-maximum) for x in logits)) - logits[token]

def compare(args, model, reference_model, mode, corpus_tokens, baseline, baseline_weights):
    records = []
    with server(args.server, reference_model, args.work_dir / f'{model.stem}-{mode}.log') as (url, props, invocation):
        for prompt in PROMPTS:
            result = command(str(args.rust_generate.resolve()), str(model), ','.join(map(str, prompt)), '16', '256', '256')
            fields = dict(line.split(': ', 1) for line in result.splitlines())
            actual = json.loads(fields['generated_ids'])
            logits = json.loads(fields['prefill_last_logits'])
            reference = request(url, '/completion', dict(prompt=prompt, n_predict=16,
                temperature=-1, seed=0, repeat_penalty=1, top_k=0, top_p=1, min_p=0,
                return_tokens=True, n_probs=512, cache_prompt=False, post_sampling_probs=False))
            probabilities = reference.get('completion_probabilities', reference.get('probs'))[0]['top_logprobs']
            if len(logits) != 512 or {x['id'] for x in probabilities} != set(range(512)):
                raise AssertionError('all 512 probabilities required')
            p = distribution(logits)
            maximum_error = max(abs(p[x['id']] - math.exp(x['logprob'])) for x in probabilities)
            if not math.isfinite(maximum_error):
                raise AssertionError('nonfinite probability error')
            matches = actual == reference['tokens']
            if mode == 'expanded-f32' and (not matches or maximum_error > 2e-5):
                raise AssertionError(f'expanded reference mismatch: {prompt}, {maximum_error}, {matches}')
            records.append(dict(prompt=prompt, rust_ids=actual, reference_ids=reference['tokens'],
                exact_greedy_match=matches, max_prefill_probability_abs_error=maximum_error))
    total_nll = 0.
    baseline_nll = 0.
    agreement = 0
    total_tv = 0.
    count = 0
    documents = []
    for tokens, expected in zip(corpus_tokens, baseline):
        logits, payload = rows(args.rust_logits, model, tokens[:-1])
        doc_nll = sum(nll(row, token) for row, token in zip(logits, tokens[1:]))
        doc_baseline = sum(nll(row, token) for row, token in zip(expected, tokens[1:]))
        total_nll += doc_nll
        baseline_nll += doc_baseline
        for row, base in zip(logits, expected):
            agreement += max(range(512), key=row.__getitem__) == max(range(512), key=base.__getitem__)
            total_tv += sum(abs(a-b) for a,b in zip(distribution(row), distribution(base))) / 2
        count += len(logits)
        documents.append(dict(token_ids=tokens, predicted_tokens=len(logits), negative_log_likelihood=doc_nll,
                              fp32_negative_log_likelihood=doc_baseline))
    return dict(model_sha256=sha(model), model_file_bytes=model.stat().st_size,
        reference_model_sha256=sha(reference_model), reference_mode=mode,
        reference_build_info=props['build_info'], reference_invocation=invocation,
        records=records, weight_payload_bytes=payload, fp32_weight_payload_bytes=baseline_weights,
        quality=dict(predicted_tokens=count, mean_negative_log_likelihood=total_nll/count,
            perplexity=math.exp(total_nll/count), fp32_perplexity=math.exp(baseline_nll/count),
            perplexity_ratio_to_fp32=math.exp((total_nll-baseline_nll)/count),
            greedy_agreement_with_fp32=agreement/count, mean_total_variation_to_fp32=total_tv/count,
            documents=documents))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['model', 'reference-source', 'quantizer', 'server', 'rust-generate', 'rust-logits', 'work-dir', 'corpus', 'output']:
        parser.add_argument('--'+name, type=pathlib.Path, required=True)
    parser.add_argument("--formats", nargs="+", choices=["Q4_0", "Q8_0", "BF16"], default=["Q4_0", "Q8_0"])
    args = parser.parse_args()
    if sha(args.model) != MODEL_SHA256:
        parser.error('FP32 model differs from pinned stories260K')
    if command('git', '-C', str(args.reference_source), 'rev-parse', 'HEAD') != REFERENCE_REVISION:
        parser.error('reference source revision differs from pin')
    if command('git', '-C', str(args.reference_source), 'status', '--porcelain'):
        parser.error('reference source must be clean')
    source_hash = source_sha256()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(args.corpus.read_text())
    with server(args.server, args.model, args.work_dir / 'tokenizer.log') as (url, _, _):
        tokens = [request(url, '/tokenize', dict(content=text, add_special=True))['tokens'] for text in corpus['documents']]
    if any(len(ids) < 2 or len(ids) > 256 for ids in tokens):
        raise AssertionError('each corpus document must contain 2..=256 tokens')
    baseline = []
    for ids in tokens:
        logits, baseline_weights = rows(args.rust_logits, args.model, ids[:-1])
        baseline.append(logits)
    results = {}
    invocations = []
    for format_name in args.formats:
        suffix = '' if format_name == 'BF16' else '-f32down'
        model = args.work_dir / f'stories260K-{format_name}{suffix}.gguf'
        overrides = [] if format_name == 'BF16' else ['--tensor-type', 'ffn_down=f32']
        expanded = args.work_dir / f'stories260K-{format_name}-expanded.gguf'
        for invocation in [
            [str(args.quantizer.resolve()), '--pure', *overrides, str(args.model.resolve()), str(model.resolve()), format_name, '1'],
            [str(args.quantizer.resolve()), '--allow-requantize', str(model.resolve()), str(expanded.resolve()), 'F32', '1']]:
            with (args.work_dir / f'{pathlib.Path(invocation[-3]).stem}.quantize.log').open('w') as log:
                subprocess.run(invocation, check=True, stdout=log, stderr=subprocess.STDOUT)
            invocations.append(invocation)
        results[format_name] = {}
        for mode, reference in [('native-quantized', model), ('expanded-f32', expanded)]:
            results[format_name][mode] = compare(args, model, reference, mode, tokens, baseline, baseline_weights)
            print(f'{"PASS" if mode == "expanded-f32" else "MEASURED"} {format_name} {mode}', flush=True)
    if source_hash != source_sha256():
        raise AssertionError("workspace source changed during qualification")
    report = dict(schema_version=1, rust_source_sha256=source_hash, measured_at_utc=datetime.now(timezone.utc).isoformat(),
        model_sha256=sha(args.model), reference_revision=REFERENCE_REVISION,
        qualification_script_sha256=sha(pathlib.Path(__file__)),
        quantizer_sha256=sha(args.quantizer), reference_server_sha256=sha(args.server),
        reference_shared_libraries={p.name: sha(p) for p in sorted(args.server.parent.glob('*.so'))},
        quantization_invocations=invocations, corpus_sha256=sha(args.corpus),
        corpus_description=corpus['description'], corpus_tokenizer='pinned llama.cpp, FP32 model vocabulary, add_special=true',
        rust_git_commit=command('git', 'rev-parse', 'HEAD'), rust_git_dirty=bool(command('git', 'status', '--porcelain')),
        rust_generate_sha256=sha(args.rust_generate), rust_logits_sha256=sha(args.rust_logits),
        platform=platform.platform(), expanded_reference_probability_absolute_tolerance=2e-5,
        native_quantized_acceptance='Descriptive measurement only: FP32 activations differ from reference activation quantization. No probability threshold or universal greedy parity claim.',
        scope='Tiny trained checkpoint, 3 greedy prompts, project-authored toy corpus; no representative perplexity, training exclusion, broad model or performance qualification.',
        results=results)
    args.output.write_text(json.dumps(report, indent=2)+'\n')

if __name__ == '__main__':
    main()
