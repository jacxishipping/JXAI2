#!/usr/bin/env python3
"""Local qualification-only Gemma3ForCausalLM FP32 oracle over expanded GGUF.

Configuration describes the pinned converted GGUF, not a downloaded/gated HF
checkpoint. No model arithmetic, tokenizer, network or production dependency.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import struct
import time
MODEL_REVISION='360e988e4c99209d62d171ca1a46aceb4b224791'
MODEL_SHA256='e00cf79514204dfe2f4d6943f277ffea7fd8a4c8e955b4b7a869cfc157694881'
EXPANDED_SHA256='4ef3d3f482a20033c6f461cf47eb4be0848a3764e2ca985168878a10e3300e83'
VOCABULARY=262144
WINDOW=512
INTERVAL=6

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prompts():
    # Explicit IDs: BOS, then repeated GGUF pieces " Once upon a time, the
    # little girl read a book."; no tokenizer compatibility claim.
    story=[9920,3324,496,990,236764,506,2268,3953,1676,496,2260,236761]
    long=[2]+story*44
    return [('hello',[2,9259]),('capital',[2,669,5279,529,7001,563])]+[(f'prefix-{n}',long[:n])for n in [511,512,513]]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['model','manifest','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    a=p.parse_args()
    if sha(a.model)!=EXPANDED_SHA256:p.error('expanded checkpoint pin differs')
    import torch,transformers
    from transformers import Gemma3TextConfig,Gemma3ForCausalLM
    from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
    if torch.__version__!='2.9.1+cpu' or transformers.__version__!='4.57.3':p.error('requires pinned torch 2.9.1+cpu / transformers 4.57.3')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_flush_denormal(False)
    manifest=json.loads(a.manifest.read_text());assert manifest['file_len']==a.model.stat().st_size
    m=manifest['metadata'];integer=lambda k:m['gemma3.'+k]['value']
    floating=lambda k:struct.unpack('<f',struct.pack('<I',integer(k)))[0]
    assert (integer('embedding_length'),integer('attention.head_count'),integer('attention.head_count_kv'),integer('attention.key_length'),integer('attention.value_length'),integer('feed_forward_length'),integer('block_count'),integer('attention.sliding_window'))==(640,4,1,256,256,2048,18,WINDOW)
    assert m['general.architecture']['value']=='gemma3'
    # Defaults match pinned llama.cpp Gemma3 mapping; unknown execution fields
    # would require an explicit adapter update, not a silent HF default.
    assert {k for k in m if k.startswith('gemma3.')}=={'gemma3.'+k for k in ['embedding_length','attention.head_count','attention.head_count_kv','attention.key_length','attention.value_length','attention.layer_norm_rms_epsilon','feed_forward_length','block_count','context_length','rope.freq_base','attention.sliding_window']}
    config=Gemma3TextConfig(vocab_size=VOCABULARY,hidden_size=640,intermediate_size=2048,num_hidden_layers=18,num_attention_heads=4,num_key_value_heads=1,head_dim=256,hidden_activation='gelu_pytorch_tanh',rms_norm_eps=floating('attention.layer_norm_rms_epsilon'),max_position_embeddings=integer('context_length'),rope_theta=floating('rope.freq_base'),rope_local_base_freq=10000.,rope_scaling=None,query_pre_attn_scalar=256,sliding_window=WINDOW,layer_types=['full_attention' if (l+1)%INTERVAL==0 else 'sliding_attention' for l in range(18)],tie_word_embeddings=True,bos_token_id=2,eos_token_id=1,pad_token_id=0,attention_bias=False,attn_logit_softcapping=None,final_logit_softcapping=None,use_bidirectional_attention=False,attn_implementation='eager')
    with torch.device('meta'):model=Gemma3ForCausalLM(config)
    names={'token_embd.weight':'model.embed_tokens.weight','output_norm.weight':'model.norm.weight'}
    for l in range(18):
        for old,new in [('attn_norm','input_layernorm'),('attn_q','self_attn.q_proj'),('attn_k','self_attn.k_proj'),('attn_v','self_attn.v_proj'),('attn_output','self_attn.o_proj'),('ffn_norm','pre_feedforward_layernorm'),('ffn_gate','mlp.gate_proj'),('ffn_up','mlp.up_proj'),('ffn_down','mlp.down_proj'),('attn_q_norm','self_attn.q_norm'),('attn_k_norm','self_attn.k_norm'),('post_attention_norm','post_attention_layernorm'),('post_ffw_norm','post_feedforward_layernorm')]:names[f'blk.{l}.{old}.weight']=f'model.layers.{l}.{new}.weight'
    data=torch.from_file(str(a.model.resolve()),shared=False,size=a.model.stat().st_size//4,dtype=torch.float32)
    state={}
    for t in manifest['tensors']:
        assert t['tensor_type']=='F32' and t['file_offset']%4==0 and t['byte_len']%4==0
        assert t['file_offset']>=manifest['data_offset'] and t['file_offset']+t['byte_len']<=a.model.stat().st_size
        off=t['file_offset']//4;value=data[off:off+t['byte_len']//4].view(*reversed(t['dimensions']))
        # Gemma GGUF Q/K stays split-half; no Llama row permutation.
        # Converter already added one to all RMS weights. Undo ONLY this storage
        # transformation because Transformers implements its own (1 + weight).
        if len(t['dimensions'])==1:value=value-1.
        key=names[t['name']];assert key not in state;state[key]=value
    assert len(state)==len(names)==236
    state['lm_head.weight']=state['model.embed_tokens.weight']
    model.load_state_dict(state,strict=True,assign=True)
    model.model.rotary_emb=Gemma3RotaryEmbedding(config,device='cpu')
    local=copy.deepcopy(config);local.rope_theta=10000.;local.rope_scaling={'rope_type':'default'}
    model.model.rotary_emb_local=Gemma3RotaryEmbedding(local,device='cpu')
    model.model.embed_tokens.embed_scale=torch.tensor(640**0.5,dtype=torch.float32,device='cpu')
    model.eval();assert all(v.dtype==torch.float32 and v.device.type=='cpu' for v in model.parameters());assert config._attn_implementation=='eager'
    records=[];start=time.monotonic()
    with torch.inference_mode():
        for name,ids in prompts():
            def last(seq):
                logits=model(torch.tensor([seq],dtype=torch.int64),use_cache=False,logits_to_keep=1).logits[0,-1]
                assert logits.numel()==VOCABULARY and torch.isfinite(logits).all()
                return logits
            first=last(ids);logits=first.tolist();generated=[];seq=ids.copy()
            for step in range(8):
                token=int((first if step==0 else last(seq)).argmax());generated.append(token)
                if token==1:break
                seq.append(token)
            # Full-causal control uses the same local/global rotary frequencies.
            # Only the mask changes, isolating stale-key visibility.
            original=config.sliding_window;config.sliding_window=32768
            try:full=last(ids).tolist()
            finally:config.sliding_window=original
            records.append(dict(name=name,prompt=ids,generated_ids=generated,logits=logits,full_causal_logits=full))
            print(f'{name}: {len(ids)} -> {generated}',flush=True)
    base=pathlib.Path(transformers.__file__).parent;torchbase=pathlib.Path(torch.__file__).parent
    files={str(base/r):sha(base/r)for r in ['models/gemma3/configuration_gemma3.py','models/gemma3/modeling_gemma3.py','modeling_rope_utils.py','masking_utils.py','cache_utils.py','modeling_utils.py','activations.py']}
    files.update({str(torchbase/r):sha(torchbase/r)for r in ['lib/libtorch_cpu.so','lib/libtorch_python.so','lib/libc10.so']})
    result=dict(schema_version=1,reference='Transformers Gemma3ForCausalLM eager CPU, full-sequence use_cache=false; configuration from converted GGUF + pinned llama.cpp defaults',torch_version=torch.__version__,transformers_version=transformers.__version__,packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},python=platform.python_version(),torch_build=torch.__config__.show(),reference_files_sha256=files,reference_script_sha256=sha(pathlib.Path(__file__)),model_sha256=sha(a.model),manifest_sha256=sha(a.manifest),configuration=config.to_dict(),attention_implementation=config._attn_implementation,threads=1,interop_threads=1,deterministic_algorithms=True,use_cache=False,stop_token=1,requested_new_tokens=8,elapsed_seconds=time.monotonic()-start,records=records)
    a.output.write_text(json.dumps(result)+'\n')
if __name__=='__main__':main()
