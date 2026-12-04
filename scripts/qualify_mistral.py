#!/usr/bin/env python3
"""Qualify explicit Mistral sliding-window inference, including boundary negatives.

Consumes existing local artifacts only. Transformers supplies the windowed model
oracle; pinned llama.cpp is a separately labelled full-causal comparison because
its legacy llama mapping does not apply this checkpoint's omitted window field.
"""
import argparse
import hashlib
import json
import math
import pathlib
import platform
from datetime import datetime,timezone
from mistral_reference import MODEL_REVISION,MODEL_SHA256,EXPANDED_SHA256,ORIGINAL_REVISION,CONFIG_SHA256,TOKENIZER_SHA256,WINDOW,VOCABULARY
from qualify_llama import command,REFERENCE_REVISION
from qualify_quantized_llama import distribution,request,server,sha,source_sha256
from qualify_qwen2 import cached
TOLERANCE=2e-5

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model','expanded-model','transformers-reference','reference-source','server','quantizer','rust-example','work-dir','output']:
        p.add_argument('--'+name,type=pathlib.Path,required=True)
    a=p.parse_args();root=pathlib.Path(__file__).resolve().parent.parent
    for path,digest in [(a.model,MODEL_SHA256),(a.expanded_model,EXPANDED_SHA256)]:
        if sha(path)!=digest:p.error(f'pinned model differs: {path}')
    if command('git','-C',str(a.reference_source),'rev-parse','HEAD')!=REFERENCE_REVISION or command('git','-C',str(a.reference_source),'status','--porcelain'):p.error('llama.cpp source must be clean at the pinned revision')
    hf=json.loads(a.transformers_reference.read_text())
    for key,value in [('torch_version','2.9.1+cpu'),('transformers_version','4.57.3'),('attention_implementation','eager'),('use_cache',False),('model_sha256',EXPANDED_SHA256),('config_sha256',CONFIG_SHA256),('tokenizer_sha256',TOKENIZER_SHA256),('threads',1),('interop_threads',1),('deterministic_algorithms',True)]:
        if hf[key]!=value:p.error(f'Transformers reference profile differs: {key}')
    if hf['reference_script_sha256']!=sha(root/'scripts/mistral_reference.py'):p.error('reference helper changed since capture')
    for file,digest in hf['reference_files_sha256'].items():
        if sha(pathlib.Path(file))!=digest:p.error(f'installed reference file changed: {file}')
    if [len(r['prompt']) for r in hf['records']]!=[4,31,32,33,65]:p.error('boundary prompts missing')
    if hf['configuration']['sliding_window']!=WINDOW:p.error('window profile differs')
    source_hash=source_sha256();a.work_dir.mkdir(parents=True,exist_ok=True)
    libraries={f.name:sha(f) for f in sorted(a.server.parent.glob('*.so'))}
    identity=dict(server_sha256=sha(a.server),libraries=libraries,model_sha256=EXPANDED_SHA256,revision=REFERENCE_REVISION,server_helper_sha256=sha(root/'scripts/qualify_quantized_llama.py'),threads=1,context=256,batch=8,ubatch=8,cache_k='f32',cache_v='f32',flash_attention=False,mask='full causal; missing Mistral SWA metadata is NOT repaired or inferred')
    rust_identity=dict(binary_sha256=sha(a.rust_example),model_sha256=MODEL_SHA256,context=128,budget_mib=2048)
    def run_rust(ids,window,new):
        result={name:json.loads(value) for name,value in (line.split(': ',1) for line in command(str(a.rust_example.resolve()),str(a.model.resolve()),str(window),','.join(map(str,ids)),str(new),'128','2048').splitlines())}
        if result['weight_payload_bytes']!=263600768 or result['sliding_window']!=window:raise AssertionError('retained model payload or window differs')
        logits=result['prefill_last_logits']
        if len(logits)!=VOCABULARY or not all(math.isfinite(x) for x in logits):raise AssertionError('full finite vocabulary required')
        return result
    records=[]
    with server(a.server,a.expanded_model,a.work_dir/'llama-full-causal.log',startup_timeout=180,extra_args=['--batch-size','8','--ubatch-size','8']) as (url,props,invocation):
        for i,ref in enumerate(hf['records']):
            ids=ref['prompt'];actual=cached(a.work_dir/f'rust-windowed-{i}.json',dict(**rust_identity,prompt=ids,window=WINDOW,new_tokens=8),lambda:run_rust(ids,WINDOW,8))
            ours=distribution(actual['prefill_last_logits']);expected=distribution(ref['logits']);unmasked=distribution(ref['full_causal_logits'])
            error=max(abs(x-y)for x,y in zip(ours,expected));greedy=actual['generated_ids']==ref['generated_ids']
            if error>TOLERANCE or not greedy:raise AssertionError(f'windowed mismatch {ref["name"]}: probability={error}, exact greedy={greedy}')
            contrast=max(abs(x-y)for x,y in zip(expected,unmasked))
            if len(ids)<=WINDOW and contrast!=0:raise AssertionError('window changed pre-boundary attention')
            if len(ids)>WINDOW and contrast<1e-6:raise AssertionError('windowed negative control did not distinguish old keys')
            # Run the same Rust model with a full-context window, as a negative
            # control. This must match the separately unmasked HF computation.
            full=cached(a.work_dir/f'rust-full-{i}.json',dict(**rust_identity,prompt=ids,window=128,new_tokens=0),lambda:run_rust(ids,128,0))
            full_error=max(abs(x-y)for x,y in zip(distribution(full['prefill_last_logits']),unmasked))
            if full_error>TOLERANCE:raise AssertionError('full-causal Rust/HF control differs')
            body=dict(prompt=ids,n_predict=1,temperature=-1,seed=0,repeat_penalty=1,top_k=0,top_p=1,min_p=0,return_tokens=True,n_probs=VOCABULARY,cache_prompt=False,post_sampling_probs=False)
            response=cached(a.work_dir/f'llama-full-{i}.json',dict(**identity,request=body),lambda:request(url,'/completion',body))
            probabilities=response.get('completion_probabilities',response.get('probs'))[0]['top_logprobs']
            if len(probabilities)!=VOCABULARY or {r['id'] for r in probabilities}!=set(range(VOCABULARY)):raise AssertionError('complete reference probability vector required')
            raw={r['id']:math.exp(r['logprob'])for r in probabilities};mass=math.fsum(raw.values());normalized={id:v/mass for id,v in raw.items()}
            cpp_full_error=max(abs(unmasked[id]-normalized[id])for id in raw)
            if cpp_full_error>TOLERANCE:raise AssertionError(f'full-causal llama.cpp/HF control differs: {cpp_full_error}')
            records.append(dict(name=ref['name'],prompt=ids,prompt_tokens=len(ids),requested_new_tokens=8,generated_ids=actual['generated_ids'],reference_ids=ref['generated_ids'],exact_greedy_match=greedy,full_vocabulary=VOCABULARY,windowed_probability_absolute_error=error,windowed_logit_absolute_error=max(abs(x-y)for x,y in zip(actual['prefill_last_logits'],ref['logits'])),windowed_vs_full_causal_probability_difference=contrast,rust_full_vs_hf_full_probability_error=full_error,llama_full_vs_hf_full_probability_error=cpp_full_error,llama_full_probability_mass=mass,llama_full_raw_probability_error=max(abs(unmasked[id]-raw[id])for id in raw),rust_windowed_logit_sha256=hashlib.sha256(json.dumps(actual['prefill_last_logits']).encode()).hexdigest(),transformers_windowed_logit_sha256=hashlib.sha256(json.dumps(ref['logits']).encode()).hexdigest(),weight_payload_bytes=actual['weight_payload_bytes']))
            print(f'PASS {ref["name"]}: {len(ids)} prompt IDs, error={error:.8g}, window effect={contrast:.8g}, cpp-full control={cpp_full_error:.8g}',flush=True)
    if source_hash!=source_sha256() or libraries!={f.name:sha(f)for f in sorted(a.server.parent.glob('*.so'))}:raise AssertionError('sources/reference changed during qualification')
    for file,digest in hf['reference_files_sha256'].items():
        if sha(pathlib.Path(file))!=digest:raise AssertionError('installed reference changed during qualification')
    hf_summary={k:v for k,v in hf.items()if k!='records'}
    report=dict(schema_version=1,measured_at_utc=datetime.now(timezone.utc).isoformat(),rust_source_sha256=source_hash,rust_git_commit=command('git','rev-parse','HEAD'),rust_git_dirty=bool(command('git','status','--porcelain')),rust_example_sha256=sha(a.rust_example),qualification_script_sha256=sha(pathlib.Path(__file__)),rustc=command('rustc','-Vv'),platform=platform.platform(),cpu=command('lscpu'),model_repository='afrideva/TinyMistral-248M-GGUF',model_revision=MODEL_REVISION,model_sha256=MODEL_SHA256,original_repository='Locutusque/TinyMistral-248M',original_revision=ORIGINAL_REVISION,original_config_sha256=CONFIG_SHA256,expanded_model_sha256=EXPANDED_SHA256,quantizer_sha256=sha(a.quantizer),window_source='Original pinned config.json sliding_window=32; absent in this old converted GGUF; explicit runtime option, no silent inference or payload/header mutation.',window=WINDOW,context=128,weight_payload_bytes=263600768,tolerance=TOLERANCE,transformers_reference_sha256=sha(a.transformers_reference),transformers_reference=hf_summary,reference_requirements_sha256=sha(root/'scripts/requirements-mistral-reference.txt'),llama_full_causal_identity=identity,llama_full_causal_invocation=invocation,llama_build_info=props['build_info'],normalization='All full-vocabulary distributions normalized with stable f64 softmax; CPP exp(logprob) vector normalized by math.fsum mass. No IDs omitted.',scope='Trained converted TinyMistral-248M Q8_0 with F32 activations; exact eight-token continuations across the 32-position SWA boundary against Transformers eager FP32 over the same expanded weights. Pinned llama.cpp is a full-causal control only, NOT a sliding-window oracle for this legacy mapping. No original unquantized weight/task-quality parity, GGUF tokenizer/chat support, production performance or broader Mistral-family claim.',records=records)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
