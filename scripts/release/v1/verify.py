"""Verify retained candidate artifacts and write a bounded release qualification.
Run only after collect.py has observed all exact-commit jobs terminal/successful.
"""
from pathlib import Path
import collections,hashlib,json,re,subprocess,sys,zipfile
ROOT=Path(__file__).resolve().parent
REPO=Path.cwd()
SHA='bac79680ae7049f9cc230726d975fe25ef29f07e'
SOURCE='dfb1a7b98acbde076080d94b2e6e7a392b88ed5db32f5d13a5365e8ba4818094'
sys.path.insert(0,str(REPO/'scripts'))
from track_performance import compare

def h(data): return hashlib.sha256(data).hexdigest()
def read(path): return json.loads(path.read_text())
def archives(kind):
 for a in read(ROOT/kind/'artifacts.json')['artifacts']:
  p=ROOT/kind/'archives'/f"{a['id']}.zip"
  assert h(p.read_bytes())==a['digest'].removeprefix('sha256:')
  yield a['name'],zipfile.ZipFile(p)
def member(z,suffix):
 matches=[n for n in z.namelist() if n==suffix or n.endswith('/'+suffix)]
 assert len(matches)==1,(suffix,matches)
 return z.read(matches[0])
def identity(d):
 assert d['rust_source_sha256']==SOURCE
 assert d.get('rust_git_commit',d.get('git_commit'))==SHA
 assert not d.get('rust_git_dirty',d.get('git_dirty',False))

assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==SHA
assert not subprocess.check_output(['git','status','--porcelain'],text=True).strip()
inventory=read(ROOT/'ci-inventory.json')
assert inventory['commit']==SHA and len(inventory['workflows'])==8
assert all(r['qualified'] for r in inventory['workflows'])
assert read(ROOT/'source-artifact-verification.json')['rust_source_sha256']==SOURCE
catalogue=read(REPO/'docs/compatibility.json')
checkpoints={r['id']:r for r in catalogue['checkpoints']}
summary={'schema_version':1,'status':'qualified_for_publication_with_documented_limits','version':'1.0.0',
 'commit':SHA,'rust_source_sha256':SOURCE,'repository':'jacxishipping/JXAI2',
 'review_scope':'Automated engineering/author review under the user request to complete M0–M9. Not an independent human/security audit or exhaustive correctness proof.',
 'ci_inventory':'ci-inventory.json','portability':[],'native':[],'safety':[],'performance':[],'api':{},'advisories':{},'baseline':{},'fuzz':{},
 'source_artifact_verification':'source-artifact-verification.json','source_review':'source-review.json',
 'milestone_criteria':'The versioned source contains docs/MILESTONE_ACCEPTANCE.md with every original roadmap exit, demo/report and known limit. This external exact-commit qualification supplements its pre-publication status; publication remains a separate required step.'}
for name,z in archives('ci'):
 if not name.startswith('trained-checkpoints-'): continue
 with z:
  registry=json.loads(member(z,'registry.json'));identity(registry)
  assert len(registry['records'])==len(checkpoints)==7
  for record in registry['records']:
   c=checkpoints[record['checkpoint_id']];r=record['result']
   assert r['verified_sha256']==c['sha256'] and r['verified_file_len']==c['file_len']
   assert r['generated_ids']==[c['smoke_first_id']]
  admission=json.loads(member(z,'shared-admission.json'));identity(admission)
  cases=[c for r in admission['records'] for c in r['result']['cases']]
  assert len(cases)==80
  assert all(c['released_after_results_drop'] and c['exact_direct_logits'] for c in cases)
  reference=json.loads(member(z,'intermediate-reference.json'))
  assert reference['reference_revision']=='59b716523f1ba73be12a9f0f51eb4c072b7fa523'
  assert reference['numpy']=='2.5.5' and len(reference['records'])==7
  values=sum(len(r['scaled_embedding'])+len(r['layer0_attention_norm']) for r in reference['records'])
  assert values==16896
  trace=member(z,'intermediates.log').decode()
  for checkpoint in checkpoints:
   assert f'checkpoint {checkpoint}: GGUF v3; reset/repeat logits matched' in trace
  assert '1 passed; 0 failed; 0 ignored' in trace
  regression=member(z,'regressions.log').decode()
  passed=re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored',regression)
  assert len(passed)==8 and all(row==('1','0','0') for row in passed)
  summary['native'].append({'artifact':name,'checkpoint_identities_verified':7,'integration_harnesses_passed':8,'admission_cases':80,'intermediate_values_checked':values,'gguf_version':3,'reset_repeat_full_logits_exact':True,'reference_json_sha256':h(member(z,'intermediate-reference.json'))})
assert len(summary['native'])==2
for name,z in archives('memory-safety'):
 with z:
  d=json.loads(member(z,'report.json'));identity(d)
  for record in d['records']:
   assert record['exit_code']==0 and record['failed']==0 and record['ignored']==0
   assert h(member(z,record['log']))==record['log_sha256']
  total=sum(r['passed'] for r in d['records'])
  assert total==({'asan':77,'miri':25,'tsan':37}[d['mode']])
  summary['safety'].append({'artifact':name,'mode':d['mode'],'target':d['target'],'passed':total,'failed':0,'scope':d.get('scope',d.get('limitations'))})
assert len(summary['safety'])==4
for name,z in archives('performance'):
 with z:
  original=json.loads(member(z,'comparison.json'))
  a=[json.loads(member(z,f'baseline-{i}.json')) for i in range(4)]
  b=[json.loads(member(z,f'candidate-{i}.json')) for i in range(4)]
  recalculated=json.loads(json.dumps(compare(a,b)))
  for key,value in recalculated.items(): assert original[key]==value,(name,key)
  assert original['candidate_build']['git_commit']==SHA
  assert original['baseline_build']['git_commit']=='cbd00adc3b1bb1e3abc404a2da9f52a705dbf97c'
  assert original['status']!='investigate_regression'
  counts=dict(collections.Counter(c['status'] for c in original['cases']))
  hardware=original['comparable_identity']['hardware']
  summary['portability'].append({'artifact':name,'architecture':hardware['architecture'],'model':hardware['model'],'features':hardware['features'],'scope':'Observed native host runtime usability. AVX-512/SVE-capable hosts execute existing AVX2/NEON/scalar implementations; no optional AVX-512/SVE kernel is claimed.'})
  summary['performance'].append({'artifact':name,'observed_status':original['status'],'case_decisions':counts,
   'release_disposition':'Retain every noisy/inconclusive case as inconclusive. Accept the source release without a new speed/no-regression claim: no Rust implementation changed versus the measured parent, only SDK guide/version/license/release metadata. No repeatable regression trigger was observed. Original named-workload improvement reports remain separately scoped historical measurements.'})
for name,z in archives('public-api'):
 with z:
  d=json.loads(member(z,'report.json'));assert d['rust_source_sha256']==SOURCE
  assert len(d['records'])==26
  for r in d['records']:
   assert r['version']=='1.0.0'
   key=r['target']+'/'+r['package']+'.txt'
   assert z.read(key)==(REPO/'docs/api'/key).read_bytes()
   assert h(z.read(key))==r['snapshot_sha256']
  assert json.loads(member(z,'checkpoint-identities.json'))==read(REPO/'docs/api/checkpoint-identities.json')
  summary['api']={'crates':13,'targets':2,'snapshots':26,'signatures_unchanged_from_reviewed_baseline':True,'checkpoint_identities_unchanged':True,'proposed_freeze':'All documented public Rust source APIs and semantic contracts; effective upon accepted v1.0.0 publication. No stable foreign ABI or independently published registry packages.'}
for name,z in archives('dependency-audit'):
 with z:
  assert member(z,'commit.txt').decode().strip()==SHA
  for item,count in [('workspace.json',96),('fuzz.json',19)]:
   d=json.loads(member(z,item));assert not d['vulnerabilities']['found'] and d['vulnerabilities']['count']==0 and not d['warnings']
   assert d['lockfile']['dependency-count']==count
  summary['advisories']={'workspace_dependencies':96,'fuzz_dependencies':19,'vulnerabilities':0,'warnings':0,'database_revision':member(z,'database-revision.txt').decode().strip(),'auditor':member(z,'auditor.txt').decode().strip()}
for name,z in archives('baseline-x86'):
 with z:
  d=json.loads(member(z,'report.json'))
  assert d['passed']==360 and d['failed']==0 and d['ignored']==9
  assert d['kvm']=={'enabled':True,'present':True}
  assert d['prepared']['git_commit']==SHA and d['prepared']['rust_source_sha256']==SOURCE
  assert d['isa_probe']['avx_child_sigill'] and all(not d['isa_probe'][f] for f in ['avx','fma','avx2','avx512f'])
  assert h(member(z,'guest-console.log'))==d['console_log_sha256']
  summary['baseline']={'passed':360,'failed':0,'large_file_ignores':9,'kvm':d['kvm'],'avx_instruction_trapped':True,'scope':d['scope']}
for name,z in archives('parser-fuzz'):
 with z:
  assert member(z,'commit.txt').decode().strip()==SHA
  log=member(z,'run.log').decode()
  matches=re.findall(r'Done (\d+) runs in (\d+) second',log)
  assert len(matches)==1 and int(matches[0][0])>1000000 and int(matches[0][1])>=180
  assert not any('/artifacts/' in n and not n.endswith('/') for n in z.namelist())
  summary['fuzz']={'runs':int(matches[0][0]),'seconds':int(matches[0][1]),'maximum_input_bytes':65536,'rss_limit_mib':512,'sanitizer':'address','scope':'Bounded GGUF parser campaign, not all loaders/tokenizers or exhaustive fuzzing.'}
summary['known_limits']=[
 'ASan uses prebuilt non-instrumented std; TSan rebuilds instrumented std. Miri applies only to the selected ownership/arena/block components. UBSan is unsupported by the pinned compiler; no UBSan pass is claimed.',
 'NUMA multi-node qualification is conditional on available hardware; observed hosts expose one node. No multi-node locality or weight relocation claim.',
 'Baseline is KVM hardware-accelerated CPU execution under a no-AVX profile with an actual SIGILL probe; not a bare-metal historical CPU or performance run.',
 'No optional AVX-512/SVE kernels, other OS/targets, stochastic sampling, chat orchestration or arbitrary checkpoint compatibility.',
 'Direct scalar retained quantized compute uses FP32 activations. Mistral/Gemma have token-ID-only qualification. Payload caps are not total RSS caps. Closed-batch latency is not a serving SLA.',
 'Historical mathematical/held-out quality/initial-optimization measurements retain original identities and are reused with source review; they are not relabelled as rerun at this candidate.',
 'The x86 performance screen has 17 inconclusive noise cases; no performance pass is claimed for them and no universal speed/no-regression guarantee is made.'
]
assert read(ROOT/'open-issues.json')==[]
summary['critical_defects']={'known_open_critical_findings_in_bounded_review':0,'open_repository_issues_at_review':0,'independent_audit':False,'qualification_is_not_exhaustive_proof':True}
assert len(summary['performance'])==2 and summary['api'] and summary['baseline'] and summary['fuzz']
(ROOT/'qualification.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Verified all eight exact-source workflows and retained artifacts; qualified for publication with documented limits.')
