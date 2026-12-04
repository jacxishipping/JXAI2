#!/usr/bin/env python3
"""Capture the complete trained Qwen2.5 vocabulary and pinned C API cases."""
import argparse
import hashlib
import json
import pathlib
import random
import re
import subprocess
from generate_spm_fixtures import linked_libraries
from qualify_llama import REFERENCE_REVISION, command
from qualify_qwen2 import MODEL_SHA256

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['model','directory-json','reference-source','reference-binary','output']:
        p.add_argument('--'+name,type=pathlib.Path,required=True)
    a = p.parse_args()
    if sha(a.model) != MODEL_SHA256: p.error('model differs from pinned Qwen2.5-0.5B Q8_0')
    if command('git','-C',str(a.reference_source),'rev-parse','HEAD') != REFERENCE_REVISION or command('git','-C',str(a.reference_source),'status','--porcelain'):
        p.error('reference must be clean at pinned revision')
    # Caller supplies the inspector's metadata record from the same pinned file;
    # the driver independently returns and checks every token and attribute.
    m = json.loads(a.directory_json.read_text())['metadata']
    def array(k): return [x['value'] for x in m[k]['value']['values']]
    tokens = array('tokenizer.ggml.tokens'); kinds = array('tokenizer.ggml.token_type'); lookup = {s:i for i,s in enumerate(tokens)}
    merges = [tuple(lookup[t] for t in s.split(' ')) for s in array('tokenizer.ggml.merges')]
    texts = ['', 'Hello','</s>', 'a</s>b','The capital of France is','2 + 2 =', 'hello world', "I'm we're THEY'VE can't i'll I'D it's IT'S", "'ſ 'S 'K 'İ 'ı", 'é e\u0301', '你好世界', 'مرحبا بالعالم', 'हिन्दी', 'ไทย', 'Ⅳ²٣９', '🏳️‍🌈👩\u200d💻', 'a\0b\x1f\x7f', '\t \r\n\v\f\u0085\u00a0\u1680\u2003\u2028\u2029\u202f\u205f\u3000', ' \t\n  hi  \r\n \t', '!!!\r\nword', '<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n', '<tool_call>{"a":2}</tool_call>', '<|endoftext|>', '\ufffd\U0010ffff', 'a'*4096, ' '*4096, '\r\n'*1024, '12３٤'*128]
    texts += [f'a{s}b{s}' for s,k in zip(tokens,kinds) if k in [2,3,4,5]]
    rng = random.Random(20261204)
    alphabet = "abcABCD01234 !?.,'\t\r\n\0é你好🌍▁\u0301\u200d\u0085Ⅳ²٣"
    texts += [''.join(rng.choice(alphabet) for _ in range(rng.randrange(1,180))) for _ in range(256)]
    # Both sides of every category boundary, in letter/number/whitespace context.
    src = (a.reference_source/'src/unicode-data.cpp').read_text().split('unicode_ranges_flags = {',1)[1].split('};',1)[0]
    ranges = [(int(x,16),int(y,16)&6) for x,y in re.findall(r'\{(0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\}',src)]
    for i,(cp,flag) in enumerate(ranges[1:],1):
        if cp >= 0x110000 or flag == ranges[i-1][1]: continue
        for c in [cp-1,cp]:
            if not 0xd800 <= c <= 0xdfff: texts.append('a'+chr(c)+' 2'+chr(c)+"'S\n")
    requests = [dict(text=t,parse_special=parse,add_bos=bos,add_eos=eos,skip_special=skip) for t in texts for parse,bos,eos,skip in [(False,False,False,False),(True,True,True,True)]]
    # Every vocabulary ID is decoded, batched without changing token-to-piece
    # semantics (Qwen BPE has no leading-space cleanup), with both skip options.
    decodes = [dict(ids=list(range(i,min(i+256,len(tokens)))),skip_special=skip) for i in range(0,len(tokens),256) for skip in [False,True]]
    decodes += [dict(ids=[i],skip_special=skip) for i in list(range(256))+list(range(151643,len(tokens))) for skip in [False,True]]
    invocation = [str(a.reference_binary.resolve()),str(a.model.resolve())]
    # Batched per-record rendering can exceed the legacy driver's 1 KiB buffer;
    # decode the qualified cases with its dynamically resized public C API path.
    result = subprocess.run(invocation,input='\n'.join(json.dumps(x,ensure_ascii=True) for x in [dict(vocab=True),*requests,*decodes])+'\n',text=True,capture_output=True)
    if result.returncode: raise RuntimeError(result.stderr[-4000:])
    responses = [json.loads(line) for line in result.stdout.splitlines()]
    definitions = responses.pop(0)['tokens']
    if len(definitions) != len(tokens) or any(t['piece'] != s or t['kind'] != (7 if k == 1 and s == '</s>' else k) for t,s,k in zip(definitions,tokens,kinds)): raise AssertionError('metadata/driver vocabulary mismatch')
    if len(responses) != len(requests)+len(decodes): raise AssertionError('missing responses')
    report = dict(schema_version=1,reference_revision=REFERENCE_REVISION,model_sha256=sha(a.model),reference_binary_sha256=sha(a.reference_binary),reference_libraries=linked_libraries(a.reference_binary),driver_sha256=sha(pathlib.Path(__file__).with_name('tokenizer_reference.cpp')),generator_sha256=sha(pathlib.Path(__file__)),unicode_source_sha256=sha(a.reference_source/'src/unicode-data.cpp'),invocation=invocation,scope='Qwen2 byte BPE, explicit BOS/EOS, parse_special opt-in; default always recognizes USER_DEFINED; every ID rendered with both special flags. No chat-template evaluation.',reference_kind_overrides=[[i,k,t['kind']] for i,(k,t) in enumerate(zip(kinds,definitions)) if k != t['kind']],tokens=tokens,kinds=[t['kind'] for t in definitions],merges=merges,cases=[dict(**req,**res) for req,res in zip(requests,responses)],decode_cases=[dict(**req,**res) for req,res in zip(decodes,responses[len(requests):])])
    for case in report['cases'] + report['decode_cases']:
        assert case['decoded_bytes'] == case.pop('rendered_bytes')
        case['decoded_hex'] = bytes(case.pop('decoded_bytes')).hex()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,separators=(',',':'))+'\n')
    print(f'Captured {len(tokens)} tokens, {len(merges)} merges, {len(requests)} encode and {len(decodes)} decode cases; {a.output.stat().st_size} bytes')
if __name__ == '__main__': main()
