#!/usr/bin/env python3
"""Verify every catalogue artifact through the release registry CLI locally.

No downloads or conversions. The JSON file map must contain exactly the IDs in
checked-in docs/compatibility.json. This is identity/routing and first-token
regression evidence, not a replacement for independent numerical qualification.
"""
import argparse
import json
import pathlib
import platform
from datetime import datetime,timezone
from qualify_llama import command
from qualify_quantized_llama import sha,source_sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['files','rust-example','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    a=p.parse_args();root=pathlib.Path(__file__).resolve().parent.parent
    catalogue_path=root/'docs/compatibility.json';catalogue=json.loads(catalogue_path.read_text());entries=catalogue['checkpoints']
    paths=json.loads(a.files.read_text())
    if not isinstance(paths,dict) or set(paths)!={e['id'] for e in entries}:p.error('file manifest must map exactly all catalogue IDs to local paths')
    for value in paths.values():
        if not isinstance(value,str) or not pathlib.Path(value).is_file():p.error('every mapped path must be an existing local file')
    source=source_sha256();binary=sha(a.rust_example);catalogue_sha=sha(catalogue_path);manifest_sha=sha(a.files)
    records=[]
    for entry in entries:
        path=pathlib.Path(paths[entry['id']]).resolve()
        invocation=[str(a.rust_example.resolve()),entry['id'],str(path),','.join(map(str,entry['smoke_prompt'])),'1','128','2048','16']
        result=json.loads(command(*invocation))
        for key,expected in [('checkpoint_id',entry['id']),('verified_sha256',entry['sha256']),('verified_file_len',entry['file_len']),('architecture',entry['architecture']),('weight_payload_bytes',entry['measured_retained_payload_bytes']),('generated_ids',[entry['smoke_first_id']]),('cached_tokens',len(entry['smoke_prompt'])+1)]:
            if result[key]!=expected:raise AssertionError(f'{entry["id"]} {key}: {result[key]} != {expected}')
        if path.stat().st_size!=entry['file_len'] or sha(path)!=entry['sha256']:raise AssertionError('input changed or Rust identity disagrees with independent SHA capture')
        records.append(dict(checkpoint_id=entry['id'],invocation=invocation,prompt=entry['smoke_prompt'],result=result,evidence_report=entry['evidence_report']))
        print('PASS '+entry['id'],flush=True)
    if source!=source_sha256() or binary!=sha(a.rust_example) or catalogue_sha!=sha(catalogue_path) or manifest_sha!=sha(a.files):raise AssertionError('source/binary/catalogue/file map changed during qualification')
    report=dict(schema_version=1,measured_at_utc=datetime.now(timezone.utc).isoformat(),rust_source_sha256=source,rust_git_commit=command('git','rev-parse','HEAD'),rust_git_dirty=bool(command('git','status','--porcelain')),rust_example_sha256=binary,catalogue_sha256=catalogue_sha,files_manifest_sha256=manifest_sha,qualification_script_sha256=sha(pathlib.Path(__file__)),rustc=command('rustc','-Vv'),platform=platform.platform(),machine=platform.machine(),context=128,budget_mib=2048,chunk=16,scope='Exact complete-file SHA256 and length verification, strict registered loading, catalogue dimension/BOS/EOS/attention-policy checks and one committed greedy token for all seven pinned artifacts on the recorded host. Existing reports supply independent mathematical evidence. Does not repeat long generations, tokenizer parity or performance/quality qualification; separately executed checkpoint tests cover longer continuations and window boundaries.',records=records)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
