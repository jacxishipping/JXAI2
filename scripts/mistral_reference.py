#!/usr/bin/env python3
"""Qualification-only eager Transformers Mistral reference over F32-expanded GGUF.

No downloads. The tensor/name/permutation adapter does not implement a decoder;
all inference, RMSNorm, rotary, attention masking and FFN use the pinned library.
"""
import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import time

MODEL_REVISION='0f29010c4bb4fb72d9df79e7b3212b3987cbd84d'
MODEL_SHA256='dc363a8e84cd930b4ab25265ae147a2b9724381fc51d055fa05366565275ebd0'
EXPANDED_SHA256='c0602088024101da5adb25aa8dba05309131fcaf9da1d34b14c381bfaa9b5268'
ORIGINAL_REVISION='e84fb52945d42de4f2361b6047decdc65426dc2b'
CONFIG_SHA256='3bbc66fb7d263fbadfaabc67330ce09116b286e05b43fafcf4dfdeb12779ce65'
TOKENIZER_SHA256='7dff1ce450cd2061ce39ed1a530a2c388161e6a55c41d75c10104f16d375e6e3'
WINDOW=32
VOCABULARY=32005

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['model','manifest','config','tokenizer','output']:
        parser.add_argument('--'+name,type=pathlib.Path,required=True)
    a=parser.parse_args()
    for path,digest in [(a.model,EXPANDED_SHA256),(a.config,CONFIG_SHA256),(a.tokenizer,TOKENIZER_SHA256)]:
        if sha(path)!=digest: parser.error(f'pinned input differs: {path}')
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import MistralConfig,MistralForCausalLM
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
    if torch.__version__!='2.9.1+cpu' or transformers.__version__!='4.57.3': parser.error('expected CPU torch 2.9.1+cpu and transformers 4.57.3')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.set_flush_denormal(False)
    config=MistralConfig(**json.loads(a.config.read_text()),attn_implementation='eager')
    assert (config.hidden_size,config.intermediate_size,config.num_hidden_layers,config.num_attention_heads,config.num_key_value_heads,config.sliding_window,config.vocab_size)==(1024,4096,12,32,8,WINDOW,VOCABULARY)
    with torch.device('meta'): model=MistralForCausalLM(config)
    mapping={'token_embd.weight':'model.embed_tokens.weight','output.weight':'lm_head.weight','output_norm.weight':'model.norm.weight'}
    for layer in range(config.num_hidden_layers):
        for old,new in [('attn_norm','input_layernorm'),('attn_q','self_attn.q_proj'),('attn_k','self_attn.k_proj'),('attn_v','self_attn.v_proj'),('attn_output','self_attn.o_proj'),('ffn_norm','post_attention_layernorm'),('ffn_gate','mlp.gate_proj'),('ffn_up','mlp.up_proj'),('ffn_down','mlp.down_proj')]:
            mapping[f'blk.{layer}.{old}.weight']=f'model.layers.{layer}.{new}.weight'
    manifest=json.loads(a.manifest.read_text());assert manifest['file_len']==a.model.stat().st_size
    data=torch.from_file(str(a.model.resolve()),shared=False,size=a.model.stat().st_size//4,dtype=torch.float32)
    state={}
    for t in manifest['tensors']:
        assert t['tensor_type']=='F32' and t['file_offset']%4==0 and t['byte_len']%4==0
        assert t['file_offset']>=manifest['data_offset'] and t['file_offset']+t['byte_len']<=a.model.stat().st_size
        offset=t['file_offset']//4;value=data[offset:offset+t['byte_len']//4].view(*reversed(t['dimensions']))
        if '.attn_q.' in t['name'] or '.attn_k.' in t['name']:
            heads=config.num_attention_heads if '.attn_q.' in t['name'] else config.num_key_value_heads
            # Inverse of the pinned GGUF converter's HF split-half -> adjacent
            # Q/K row permutation. This changes storage only, not the weights.
            value=value.reshape(heads,16,2,1024).transpose(1,2).reshape(heads*32,1024)
        key=mapping[t['name']];assert key not in state;state[key]=value
    assert len(state)==len(mapping)==111
    model.load_state_dict(state,strict=True,assign=True)
    # Non-persistent rotary buffers were created on meta; initialize them using
    # the library's own CPU implementation, rather than supplying custom phases.
    model.model.rotary_emb=MistralRotaryEmbedding(config,device='cpu');model.eval()
    assert all(p.dtype==torch.float32 and p.device.type=='cpu' for p in model.parameters())
    assert config._attn_implementation=='eager'
    tokenizer=Tokenizer.from_file(str(a.tokenizer))
    text='Once upon a time, a small bird flew over the forest and saw a little girl reading a book about the stars. '
    long_ids=[config.bos_token_id]+tokenizer.encode(text*4,add_special_tokens=False).ids
    assert len(long_ids)>=65
    prompts=[('short',[1,450,4996,338])]+[(f'prefix-{n}',long_ids[:n]) for n in [31,32,33,65]]
    records=[];start=time.monotonic()
    with torch.inference_mode():
        for name,ids in prompts:
            def last(prompt):
                result=model(torch.tensor([prompt],dtype=torch.int64),use_cache=False).logits[0,-1]
                assert result.numel()==VOCABULARY and torch.isfinite(result).all()
                return result
            logits=last(ids).tolist();generated=[];current=ids.copy()
            for _ in range(8):
                token=int(last(current).argmax());generated.append(token)
                if token==32001:break
                current.append(token)
            config.sliding_window=None
            try: unmasked=last(ids).tolist()
            finally: config.sliding_window=WINDOW
            records.append(dict(name=name,prompt=ids,generated_ids=generated,logits=logits,full_causal_logits=unmasked))
            print(f'{name}: {len(ids)} prompt IDs -> {generated}',flush=True)
    base=pathlib.Path(transformers.__file__).parent;torch_base=pathlib.Path(torch.__file__).parent
    observed_files={str(base/relative):sha(base/relative) for relative in ['models/mistral/configuration_mistral.py','models/mistral/modeling_mistral.py','modeling_rope_utils.py','masking_utils.py','cache_utils.py','modeling_utils.py']}
    for relative in ['lib/libtorch_cpu.so','lib/libtorch_python.so','lib/libc10.so']:
        observed_files[str(torch_base/relative)]=sha(torch_base/relative)
    result=dict(schema_version=1,reference='Transformers MistralForCausalLM eager CPU, full-sequence use_cache=false',torch_version=torch.__version__,transformers_version=transformers.__version__,packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()},python=platform.python_version(),torch_build=torch.__config__.show(),reference_files_sha256=observed_files,reference_script_sha256=sha(pathlib.Path(__file__)),model_sha256=sha(a.model),manifest_sha256=sha(a.manifest),config_sha256=sha(a.config),tokenizer_sha256=sha(a.tokenizer),configuration=config.to_dict(),attention_implementation=config._attn_implementation,threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),use_cache=False,stop_token=32001,requested_new_tokens=8,elapsed_seconds=time.monotonic()-start,records=records)
    a.output.write_text(json.dumps(result)+'\n')
if __name__=='__main__':main()
