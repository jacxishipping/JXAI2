#!/usr/bin/env python3
"""Qualify pinned Gemma 3 retained Q8 / FP32 activation inference locally.

Transformers FP32 tanh GELU is the numerical oracle. Pinned llama.cpp's FP16
GELU table is a labelled descriptive comparison, not identical arithmetic.
No downloads. Cached work requires exact executable, library and request pins.
"""
import argparse
import hashlib
import json
import math
import pathlib
import platform
from datetime import datetime,timezone
from gemma3_reference import MODEL_REVISION,MODEL_SHA256,EXPANDED_SHA256,VOCABULARY,WINDOW,INTERVAL,prompts
from qualify_llama import command,REFERENCE_REVISION
from qualify_quantized_llama import distribution,request,server,sha,source_sha256
from qualify_qwen2 import cached
TOLERANCE=2e-5

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model','expanded-model','transformers-reference','reference-source','server','quantizer','rust-example','work-dir','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    a=p.parse_args();root=pathlib.Path(__file__).resolve().parent.parent
    for file,digest in [(a.model,MODEL_SHA256),(a.expanded_model,EXPANDED_SHA256)]:
        if sha(file)!=digest:p.error(f'checkpoint pin differs: {file}')
    if command('git','-C',str(a.reference_source),'rev-parse','HEAD')!=REFERENCE_REVISION or command('git','-C',str(a.reference_source),'status','--porcelain'):p.error('expected clean pinned llama.cpp source')
    hf=json.loads(a.transformers_reference.read_text())
    for key,value in [('torch_version','2.9.1+cpu'),('transformers_version','4.57.3'),('attention_implementation','eager'),('use_cache',False),('model_sha256',EXPANDED_SHA256),('threads',1),('interop_threads',1),('deterministic_algorithms',True)]:
        if hf[key]!=value:p.error(f'HF reference profile differs: {key}')
    if hf['reference_script_sha256']!=sha(root/'scripts/gemma3_reference.py'):p.error('HF adapter changed after capture')
    for file,digest in hf['reference_files_sha256'].items():
        if sha(pathlib.Path(file))!=digest:p.error(f'installed reference changed: {file}')
    if [(r['name'],r['prompt']) for r in hf['records']]!=prompts():p.error('expected all pinned boundary prompts')
    if hf['configuration']['sliding_window']!=WINDOW or hf['configuration']['layer_types']!=['full_attention' if (l+1)%INTERVAL==0 else 'sliding_attention' for l in range(18)]:p.error('hybrid policy differs')
    source=source_sha256();a.work_dir.mkdir(parents=True,exist_ok=True)
    libraries={f.name:sha(f)for f in sorted(a.server.parent.glob('*.so'))}
    identity=dict(model_sha256=EXPANDED_SHA256,server_sha256=sha(a.server),libraries=libraries,revision=REFERENCE_REVISION,helper_sha256=sha(root/'scripts/qualify_quantized_llama.py'),context=1024,threads=1,batch=32,ubatch=32,cache_k='f32',cache_v='f32',flash_attention=False,gelu='pinned GGML_GELU_FP16 lookup table; arithmetic differs from FP32 tanh oracle')
    rust_identity=dict(binary_sha256=sha(a.rust_example),model_sha256=MODEL_SHA256,context=1024,budget_mib=2048,attention='reference',chunk=32)
    def run_rust(ids,probe):
        args=[str(a.rust_example.resolve()),str(a.model.resolve()),','.join(map(str,ids)),'8','1024','2048','reference','32']
        if probe:args.append(','.join(map(str,probe)))
        result={k:json.loads(v)for k,v in (line.split(': ',1)for line in command(*args).splitlines())}
        if result['weight_payload_bytes']!=463276544 or result['embedding_width']!=640 or result['cached_tokens']!=len(ids)+len(result['generated_ids']):raise AssertionError('invalid runtime payload, width or commit length')
        for key,value in result.items():
            if 'logits' in key and (len(value)!=VOCABULARY or not all(math.isfinite(x)for x in value)):raise AssertionError('all finite vocabulary logits required')
        return result
    actuals={}
    # Prefixes 511/512 are rows from the same 513-token prefill, whose causal
    # results must equal independent shorter prompts. Avoid redundant long runs.
    for index in [0,1,4]:
        r=hf['records'][index];probe=[511,512] if index==4 else []
        actuals[index]=cached(a.work_dir/f'rust-{index}.json',dict(**rust_identity,prompt=r['prompt'],probes=probe,new_tokens=8),lambda:run_rust(r['prompt'],probe))
        print(f'Rust completed {r["name"]}',flush=True)
    records=[]
    with server(a.server,a.expanded_model,a.work_dir/'llama-reference.log',startup_timeout=180,extra_args=['--batch-size','32','--ubatch-size','32'],context=1024) as (url,props,invocation):
        for index,r in enumerate(hf['records']):
            n=len(r['prompt']);generated=actuals[index]['generated_ids'] if index in actuals else None
            logits=actuals[index]['prefill_last_logits'] if index in actuals else actuals[4][f'probe_logits_{n}']
            ours=distribution(logits);expected=distribution(r['logits']);full=distribution(r['full_causal_logits'])
            error=max(abs(x-y)for x,y in zip(ours,expected));contrast=max(abs(x-y)for x,y in zip(expected,full))
            if error>TOLERANCE:raise AssertionError(f'FP32 oracle mismatch {r["name"]}: {error}')
            if generated is not None and generated!=r['generated_ids']:raise AssertionError(f'greedy mismatch {r["name"]}')
            if max(range(VOCABULARY),key=logits.__getitem__)!=r['generated_ids'][0]:raise AssertionError('boundary greedy differs')
            if n<=WINDOW and contrast!=0 or n>WINDOW and contrast<1e-6:raise AssertionError('ineffective window negative control')
            body=dict(prompt=r['prompt'],n_predict=1,temperature=-1,seed=0,repeat_penalty=1,top_k=0,top_p=1,min_p=0,return_tokens=True,n_probs=VOCABULARY,cache_prompt=False,post_sampling_probs=False)
            response=cached(a.work_dir/f'cpp-probabilities-{index}.json',dict(**identity,request=body),lambda:request(url,'/completion',body))
            values=response.get('completion_probabilities',response.get('probs'))[0]['top_logprobs']
            if len(values)!=VOCABULARY or {v['id'] for v in values}!=set(range(VOCABULARY)):raise AssertionError('complete CPP vocabulary required')
            raw={v['id']:math.exp(v['logprob'])for v in values};mass=math.fsum(raw.values())
            if not math.isfinite(mass) or mass<=0:raise AssertionError('invalid CPP probability mass')
            cpp={i:v/mass for i,v in raw.items()}
            greedy=None
            if generated is not None:
                gbody=dict(body,n_predict=8,n_probs=0)
                g=cached(a.work_dir/f'cpp-greedy-{index}.json',dict(**identity,request=gbody),lambda:request(url,'/completion',gbody));greedy=g['tokens']
            records.append(dict(name=r['name'],prompt=r['prompt'],prompt_tokens=n,reference_ids=r['generated_ids'],generated_ids=generated,exact_eight_greedy_match=None if generated is None else generated==r['generated_ids'],greedy_first_id_match=True,prefill_source='separate prompt' if index in actuals else 'causal row in 513-token prefill',full_vocabulary=VOCABULARY,probability_absolute_error=error,logit_absolute_error=max(abs(x-y)for x,y in zip(logits,r['logits'])),windowed_vs_full_causal_probability_difference=contrast,llama_probability_absolute_error=max(abs(ours[i]-v)for i,v in cpp.items()),llama_vs_hf_probability_absolute_error=max(abs(expected[i]-v)for i,v in cpp.items()),llama_raw_probability_error=max(abs(ours[i]-v)for i,v in raw.items()),llama_probability_mass=mass,llama_generated_ids=greedy,llama_exact_eight_greedy_match=None if greedy is None else generated==greedy,rust_logit_sha256=hashlib.sha256(json.dumps(logits).encode()).hexdigest(),transformers_logit_sha256=hashlib.sha256(json.dumps(r['logits']).encode()).hexdigest()))
            print(f'PASS {r["name"]}: {n} IDs, FP32 error={error:.8g}, window effect={contrast:.8g}, CPP error={records[-1]["llama_probability_absolute_error"]:.8g}',flush=True)
    if source!=source_sha256() or libraries!={f.name:sha(f)for f in sorted(a.server.parent.glob('*.so'))}:raise AssertionError('source/reference changed during measurement')
    for file,digest in hf['reference_files_sha256'].items():
        if sha(pathlib.Path(file))!=digest:raise AssertionError('installed reference changed during measurement')
    report=dict(schema_version=1,measured_at_utc=datetime.now(timezone.utc).isoformat(),model_repository='ggml-org/gemma-3-270m-GGUF',model_revision=MODEL_REVISION,model_sha256=MODEL_SHA256,expanded_model_sha256=EXPANDED_SHA256,rust_source_sha256=source,rust_git_commit=command('git','rev-parse','HEAD'),rust_git_dirty=bool(command('git','status','--porcelain')),rust_example_sha256=sha(a.rust_example),qualification_script_sha256=sha(pathlib.Path(__file__)),reference_requirements_sha256=sha(root/'scripts/requirements-mistral-reference.txt'),rustc=command('rustc','-Vv'),platform=platform.platform(),cpu=command('lscpu'),context=1024,window=WINDOW,full_attention_interval=INTERVAL,embedding_width=640,query_width=1024,weight_payload_bytes=463276544,probability_absolute_tolerance=TOLERANCE,transformers_reference_sha256=sha(a.transformers_reference),transformers_reference={k:v for k,v in hf.items()if k!='records'},llama_reference_identity=identity,llama_reference_invocation=invocation,llama_build_info=props['build_info'],quantizer_sha256=sha(a.quantizer),probability_method='Full-vocabulary stable f64 softmax for Rust/HF; CPP exp(logprob) normalized by math.fsum full mass, raw mass/errors retained.',scope='Trained converted Gemma 3 270M Q8_0, F32 activations and tanh GELU: all 262144 probabilities on five prefixes, exact eight-token continuations on hello/capital/prefix-513 (24 tokens), first greedy ID on prefix-511/512. HF uses the SAME expanded weights, inverse GGUF norm shift and GGUF/default policy; original gated HF weights/config were not fetched. CPP FP16 GELU table is descriptive arithmetic, not the FP32 numerical acceptance oracle. No general Gemma-family, tokenizer/chat, original unquantized model parity, task quality or performance qualification.',records=records)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
