#!/usr/bin/env python3
"""Measure pinned local llama.cpp prefill against a Rust prefill-model report.

Reference timing is server-reported prompt evaluation, not HTTP wall time.
Scopes differ: Rust materializes all chunk logits; reference normally keeps only
last-prompt logits. No claim of identical end-to-end work or universal ranking.
"""
import argparse
import json
import math
import pathlib
import platform
import time
from datetime import datetime, timezone
from qualify_llama import MODEL_SHA256, REFERENCE_REVISION, command
from qualify_quantized_llama import distribution, request, server, sha

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['rust-report','model','reference-source','server','work-dir','output']:
        parser.add_argument('--'+name,type=pathlib.Path,required=True)
    args=parser.parse_args()
    report=json.loads(args.rust_report.read_text())
    if report['model_sha256'] != MODEL_SHA256 or sha(args.model) != MODEL_SHA256:
        parser.error('expected pinned FP32 stories260K checkpoint')
    if command('git','-C',str(args.reference_source),'rev-parse','HEAD') != REFERENCE_REVISION:
        parser.error('reference revision mismatch')
    if command('git','-C',str(args.reference_source),'status','--porcelain'):
        parser.error('reference source must be clean')
    args.work_dir.mkdir(parents=True,exist_ok=True)
    cases=[]
    with server(args.server,args.model,args.work_dir/'prefill-server.log') as (url,props,invocation):
        for tokens in [16,64,128]:
            rust_cases=[c for c in report['cases'] if c['tokens']==tokens]
            if not rust_cases: raise AssertionError('missing Rust prompt length')
            prompt=rust_cases[0]['prompt']
            if len(prompt)!=tokens or any(c['prompt']!=prompt for c in rust_cases):
                raise AssertionError('Rust prompt mismatch')
            body=dict(prompt=prompt,n_predict=1,temperature=-1,seed=0,repeat_penalty=1,
                top_k=0,top_p=1,min_p=0,return_tokens=True,n_probs=512,
                cache_prompt=False,post_sampling_probs=False)
            reference=request(url,'/completion',body)
            probabilities=reference.get('completion_probabilities',reference.get('probs'))[0]['top_logprobs']
            if {x['id'] for x in probabilities} != set(range(512)):
                raise AssertionError('all reference probabilities required')
            errors=[]
            for case in rust_cases:
                p=distribution(case['last_logits'])
                error=max(abs(p[x['id']]-math.exp(x['logprob'])) for x in probabilities)
                if not math.isfinite(error) or error>2e-5:
                    raise AssertionError(f'last prompt probabilities differ: {error}')
                selected=max(range(512),key=case['last_logits'].__getitem__)
                if reference['tokens'] != [selected]: raise AssertionError('greedy mismatch')
                errors.append(dict(attention=case['attention'],chunk_tokens=case['chunk_tokens'],max_probability_error=error))
            body['n_probs']=0
            samples=[]
            for iteration in range(12):
                start=time.monotonic_ns()
                response=request(url,'/completion',body)
                wall=time.monotonic_ns()-start
                timing=response['timings']
                if timing['prompt_n']!=tokens:
                    raise AssertionError(f'cached/partial prompt observed: {timing}')
                if timing['prompt_ms']<=0: raise AssertionError('nonpositive prompt duration')
                if iteration>=2: samples.append(dict(prompt_ms=timing['prompt_ms'],prompt_n=timing['prompt_n'],http_wall_ns=wall))
            ordered=sorted(x['prompt_ms'] for x in samples)
            median_ms=(ordered[4]+ordered[5])/2
            cases.append(dict(tokens=tokens,prompt=prompt,reference_samples=samples,reference_prompt_median_ms=median_ms,
                numerical_verification=errors,rust_comparisons=[dict(attention=c['attention'],chunk_tokens=c['chunk_tokens'],
                rust_median_ms=c['median_ns']/1e6,rust_over_reference_time_ratio=c['median_ns']/1e6/median_ms,
                max_step_payload_bytes=c['max_step_payload_bytes']) for c in rust_cases]))
    result=dict(schema_version=1,measured_at_utc=datetime.now(timezone.utc).isoformat(),
        rust_report_sha256=sha(args.rust_report),model_sha256=MODEL_SHA256,reference_revision=REFERENCE_REVISION,
        reference_server_sha256=sha(args.server),reference_shared_libraries={p.name:sha(p) for p in sorted(args.server.parent.glob('*.so'))},
        reference_build_info=props['build_info'],reference_invocation=invocation,
        reference_source_configuration='Pinned Release CPU build; AVX2/FMA enabled, GGML_NATIVE=OFF, OpenMP off. One thread, one slot, f32 KV, flash-attn off. Not a search for the fastest reference configuration.',
        reference_scope='Server-reported prompt evaluation of all prompt tokens, verified prompt_n equals input length every run; HTTP/startup/one generated token excluded. Two warmups, ten samples, no prompt cache reuse.',
        scope_limitation='Rust includes temporary allocation, prefix copies, all per-chunk prompt logits and cache commit; reference evaluates prompt and normally retains final prompt logits. HTTP wall times are separate observations. Ratios compare reported scopes, not identical end-to-end operations.',
        prompt_scope=report['prompt_scope'],rust_hardware=report['hardware'],rust_environment=report['environment'],
        reference_platform=platform.platform(),cases=cases)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: all prompt tokens evaluated; probability/greedy verification passed for all Rust cases')

if __name__=='__main__': main()
