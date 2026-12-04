#!/usr/bin/env python3
"""Paired quantization evaluation on the author's designated TinyStories shard.

Predeclared protocol: 128 index-hash-selected stories, at most 256 next-token
targets per story, independent document contexts, BOS and no EOS. Report token-
weighted NLL/perplexity, next-token accuracy and differences versus FP32; obtain
95% paired document-bootstrap intervals from 2000 fixed-seed resamples. No
threshold, story filtering or sample selection depends on measured model output.
"""
import argparse
import hashlib
import heapq
import json
import math
import pathlib
import platform
import random
import subprocess
from datetime import datetime, timezone

from generate_spm_fixtures import linked_libraries
from prepare_quality_corpus import SHARD_SHA, verify_shard
from qualify_llama import command
from qualify_quantized_llama import distribution, nll, rows, sha, source_sha256

DOCUMENTS = 128
TARGETS = 256
RESAMPLES = 2000
SEED = 'JXAI2-M4-heldout-v1'


def array_items(path, chunk_size=65536, max_item_chars=1 << 20):
    """Bounded streaming JSON array parser; reject truncation/trailing content."""
    decoder = json.JSONDecoder()
    with path.open(encoding='utf-8') as stream:
        buffer = ''
        ended = False

        def more():
            nonlocal buffer, ended
            chunk = stream.read(chunk_size)
            ended = not chunk
            buffer += chunk

        def whitespace():
            nonlocal buffer
            while True:
                buffer = buffer.lstrip()
                if buffer or ended:
                    return
                more()

        whitespace()
        if not buffer.startswith('['):
            raise ValueError('expected JSON array')
        buffer = buffer[1:]
        first = True
        while True:
            whitespace()
            if buffer.startswith(']'):
                buffer = buffer[1:]
                whitespace()
                if buffer:
                    raise ValueError('trailing JSON content')
                return
            if not first:
                if not buffer.startswith(','):
                    raise ValueError('missing array separator')
                buffer = buffer[1:]
                whitespace()
            while True:
                try:
                    item, end = decoder.raw_decode(buffer)
                    if end > max_item_chars:
                        raise ValueError('oversize JSON item')
                    remainder = buffer[end:].lstrip()
                    if remainder and remainder[0] in ',]':
                        break
                    if ended:
                        raise ValueError('invalid/truncated array delimiter')
                    if len(buffer) > max_item_chars + chunk_size:
                        raise ValueError('oversize JSON item/delimiter')
                    more()
                except json.JSONDecodeError:
                    if ended or len(buffer) > max_item_chars:
                        raise ValueError('invalid/truncated/oversize JSON item') from None
                    more()
            buffer = buffer[end:]
            first = False
            yield item


def sample_stories(path):
    count = 0

    def candidates():
        nonlocal count
        for index, item in enumerate(array_items(path)):
            if not isinstance(item, dict) or not isinstance(item.get('story'), str):
                raise ValueError('invalid source story')
            count += 1
            rank = hashlib.sha256(SEED.encode() + index.to_bytes(8, 'little')).digest()
            yield rank, index, item['story'].strip()

    selected = sorted(heapq.nsmallest(DOCUMENTS, candidates()), key=lambda x: x[1])
    if len(selected) != DOCUMENTS:
        raise ValueError('insufficient source stories')
    return [(index, story) for _, index, story in selected], count


def score(logits, targets, baseline):
    if not logits or len(logits) != len(targets) or len(baseline) != len(logits):
        raise ValueError('teacher-forced alignment mismatch')
    loss = accuracy = agreement = variation = 0
    for row, target, base in zip(logits, targets, baseline):
        if len(row) != len(base) or not 0 <= target < len(row):
            raise ValueError('vocabulary/target mismatch')
        if not all(math.isfinite(v) for v in [*row, *base]):
            raise ValueError('nonfinite logits')
        loss += nll(row, target)
        top = max(range(len(row)), key=row.__getitem__)
        accuracy += top == target
        agreement += top == max(range(len(base)), key=base.__getitem__)
        variation += sum(abs(a-b) for a, b in zip(distribution(row), distribution(base))) / 2
    return dict(predicted_tokens=len(targets), negative_log_likelihood=loss,
                correct_next_tokens=accuracy, greedy_agreement_tokens=agreement,
                total_variation_sum=variation)


def summarize(records, baseline, resamples=RESAMPLES):
    if not records or len(records) != len(baseline):
        raise ValueError('paired documents required')
    for actual, base in zip(records, baseline):
        if actual['predicted_tokens'] != base['predicted_tokens']:
            raise ValueError('paired token counts differ')
    tokens = sum(d['predicted_tokens'] for d in records)
    loss = sum(d['negative_log_likelihood'] for d in records)
    base_loss = sum(d['negative_log_likelihood'] for d in baseline)
    rng = random.Random(SEED + '-bootstrap')
    means, deltas = [], []
    for _ in range(resamples):
        indices = [rng.randrange(len(records)) for _ in records]
        n = sum(records[i]['predicted_tokens'] for i in indices)
        actual = sum(records[i]['negative_log_likelihood'] for i in indices)
        reference = sum(baseline[i]['negative_log_likelihood'] for i in indices)
        means.append(actual / n)
        deltas.append((actual-reference) / n)

    def interval(values, transform=lambda x: x):
        values.sort()
        # Nearest-rank two-sided percentile interval, no token independence claim.
        return [transform(values[math.ceil(len(values)*q)-1]) for q in [0.025, 0.975]]

    return dict(predicted_tokens=tokens, mean_nll=loss/tokens, perplexity=math.exp(loss/tokens),
                perplexity_95pct_document_bootstrap=interval(means, math.exp),
                mean_nll_delta_to_fp32=(loss-base_loss)/tokens,
                perplexity_ratio_to_fp32=math.exp((loss-base_loss)/tokens),
                ratio_95pct_paired_document_bootstrap=interval(deltas, math.exp),
                next_token_accuracy=sum(d['correct_next_tokens'] for d in records)/tokens,
                greedy_agreement_with_fp32=sum(d['greedy_agreement_tokens'] for d in records)/tokens,
                mean_total_variation_to_fp32=sum(d['total_variation_sum'] for d in records)/tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['files', 'shard', 'rust-logits', 'rust-tokenize', 'reference-binary', 'output']:
        parser.add_argument('--'+name, type=pathlib.Path, required=True)
    args = parser.parse_args()
    verify_shard(args.shard)
    root = pathlib.Path(__file__).resolve().parent.parent
    fixture_path = root / 'crates/rci-tokenizer/tests/fixtures/stories260k-spm.json'
    fixture = json.loads(fixture_path.read_text())
    libraries = linked_libraries(args.reference_binary)
    if sha(args.reference_binary) != fixture['reference_binary_sha256'] or libraries != fixture['reference_libraries']:
        raise ValueError('reference tokenizer differs from pinned exhaustive fixture')
    catalogue_path = root / 'docs/compatibility.json'
    provenance_path = root / 'docs/qualification/heldout-corpus.json'
    entries = {e['id']: e for e in json.loads(catalogue_path.read_text())['checkpoints']
               if e['id'].startswith('stories260k-')}
    paths = json.loads(args.files.read_text())
    ids = ['stories260k-f32', 'stories260k-q4_0-f32down', 'stories260k-q8_0-f32down', 'stories260k-bf16']
    models = {key: pathlib.Path(paths[key]) for key in ids}
    helpers = [root / 'scripts' / name for name in [
        'prepare_quality_corpus.py', 'qualify_quantized_llama.py', 'qualify_llama.py',
        'generate_spm_fixtures.py', 'test_heldout_quality.py']]
    pinned = [args.files, args.rust_logits, args.rust_tokenize, args.reference_binary,
              catalogue_path, fixture_path, provenance_path, pathlib.Path(__file__),
              *helpers, *models.values()]
    hashes = {str(p.resolve()): sha(p) for p in pinned}
    source = source_sha256()
    for key, path in models.items():
        if sha(path) != entries[key]['sha256'] or path.stat().st_size != entries[key]['file_len']:
            raise ValueError('model identity mismatch')
    selected, count = sample_stories(args.shard)
    references = subprocess.run([str(args.reference_binary.resolve()), str(models[ids[0]].resolve())],
        input='\n'.join(json.dumps(dict(text=text, add_bos=True, add_eos=False, skip_special=False))
                        for _, text in selected)+'\n', text=True, capture_output=True, check=True)
    tokenizations = [json.loads(line)['tokens'] for line in references.stdout.splitlines()]
    if len(tokenizations) != DOCUMENTS:
        raise ValueError('missing reference tokenizations')
    records = {key: [] for key in ids}
    documents = []
    for (index, text), reference in zip(selected, tokenizations):
        actual = command(str(args.rust_tokenize.resolve()), str(models[ids[0]]), text, '1', '0')
        tokens = json.loads(actual.splitlines()[0].split(': ', 1)[1])
        if tokens != reference or not tokens or tokens[0] != 1:
            raise ValueError('Rust/reference tokenizer mismatch')
        used = tokens[:TARGETS+1]
        if len(used) < 2:
            raise ValueError('selected story has no target; sample is not silently filtered')
        documents.append(dict(shard_index=index, stripped_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                              complete_token_count=len(tokens), used_token_count=len(used),
                              used_ids_sha256=hashlib.sha256(json.dumps(used, separators=(',', ':')).encode()).hexdigest()))
        baseline = None
        for key in ids:
            logits, payload = rows(args.rust_logits, models[key], used[:-1])
            if payload != entries[key]['measured_retained_payload_bytes']:
                raise ValueError('unexpected retained model payload')
            if baseline is None:
                baseline = logits
            records[key].append(dict(shard_index=index, **score(logits, used[1:], baseline)))
        if len(documents) % 16 == 0:
            print(f'PASS {len(documents)}/{DOCUMENTS} stories, four formats', flush=True)
    results = {key: dict(model_sha256=entries[key]['sha256'], summary=summarize(records[key], records[ids[0]]),
                         documents=records[key]) for key in ids}
    if source != source_sha256() or hashes != {str(p.resolve()): sha(p) for p in pinned}:
        raise ValueError('qualification source/binary/model inputs changed')
    verify_shard(args.shard)
    if linked_libraries(args.reference_binary) != libraries:
        raise ValueError('reference libraries changed')
    report = dict(schema_version=1, measured_at_utc=datetime.now(timezone.utc).isoformat(),
        rust_source_sha256=source, rust_git_commit=command('git', 'rev-parse', 'HEAD'),
        rust_git_dirty=bool(command('git', 'status', '--porcelain')),
        rustc=command('rustc', '-Vv'), machine=platform.machine(), input_sha256=hashes,
        reference_revision=fixture['reference_revision'], reference_libraries=libraries,
        dataset_shard_sha256=SHARD_SHA, available_stories=count, documents=documents,
        dataset_provenance=json.loads(provenance_path.read_text()),
        sampling=dict(documents=DOCUMENTS, seed=SEED, method='smallest SHA256(seed UTF8 + index u64 little-endian), then shard order'),
        scoring=dict(max_next_token_targets=TARGETS, bos=True, eos=False, cross_document_context=False,
                     tokenizer_reference_exact=True, document_bootstrap_resamples=RESAMPLES,
                     bootstrap_seed=SEED+'-bootstrap', interval='nearest-rank percentile 2.5/97.5'),
        scope='Public author-designated held-out weight-training shard, pinned source recipe and archive. '
              'Tokenizer vocabulary training includes this shard in the published recipe; checkpoint history '
              'and semantic duplicates cannot be independently ruled out. Truncated story prefixes, '
              '128 deterministic stories, four tiny formats on this host. Not full-shard perplexity, '
              'published-author validation-loss reproduction, downstream reasoning quality, or broad model qualification.',
        results=results)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
