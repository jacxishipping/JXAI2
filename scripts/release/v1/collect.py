"""Retain exact-candidate CI metadata and digest-verified immutable artifact ZIPs.
This collector does not accept performance results or publish a release.
"""
import hashlib,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parent
REPO='jacxishipping/JXAI2'
SHA='bac79680ae7049f9cc230726d975fe25ef29f07e'
RUNS={
 'ci.yml':(47434817385,{'Linux (ubuntu-24.04)','Linux (ubuntu-24.04-arm)','Trained checkpoints (ubuntu-24.04)','Trained checkpoints (ubuntu-24.04-arm)'}),
 'performance.yml':(47434817534,{'Same-host GEMM (ubuntu-24.04)','Same-host GEMM (ubuntu-24.04-arm)'}),
 'public-api.yml':(47434817466,{'snapshot'}),
 'dependency-audit.yml':(47434817583,{'rustsec'}),
 'source-reproduction.yml':(47434817441,{'Verify source archive and rebuild without Git metadata'}),
 'baseline-x86.yml':(47434817617,{'Hardware-accelerated Linux without AVX'}),
 'memory-safety.yml':(47434817513,{'AddressSanitizer (ubuntu-24.04)','AddressSanitizer (ubuntu-24.04-arm)','Miri ownership and concurrent blocks','ThreadSanitizer pool and block ownership'}),
 'parser-fuzz.yml':(47434817464,{'parser'}),
}
ENV=dict(os.environ,XDG_CACHE_HOME=str(ROOT.parent/'gh-cache'))
def api(path):
 return json.loads(subprocess.check_output(['gh','api',f'repos/{REPO}/{path}'],env=ENV))
def save(path,data):
 path.write_text(json.dumps(data,indent=2)+'\n')
records=[]
for workflow,(run_id,names) in RUNS.items():
 run=api(f'actions/runs/{run_id}')
 assert run['head_sha']==SHA and run['path']==f'.github/workflows/{workflow}',run_id
 directory=ROOT/workflow.removesuffix('.yml');directory.mkdir(exist_ok=True)
 save(directory/'run.json',run)
 print(workflow,run['status'],run['conclusion'],flush=True)
 if run['status']!='completed' or run['conclusion']!='success':
  records.append({'workflow':workflow,'run_id':run_id,'qualified':False});continue
 jobs=api(f'actions/runs/{run_id}/jobs?per_page=100&filter=latest')
 assert jobs['total_count']==len(names)
 assert {job['name'] for job in jobs['jobs']}==names
 assert all(job['status']=='completed' and job['conclusion']=='success' for job in jobs['jobs'])
 save(directory/'jobs.json',jobs)
 artifacts=api(f'actions/runs/{run_id}/artifacts?per_page=100')
 assert artifacts['total_count']==len(artifacts['artifacts']) and artifacts['total_count']>0
 save(directory/'artifacts.json',artifacts)
 archive_dir=directory/'archives';archive_dir.mkdir(exist_ok=True)
 hashes=[]
 for artifact in artifacts['artifacts']:
  assert not artifact['expired'] and artifact['workflow_run']['head_sha']==SHA
  path=archive_dir/f"{artifact['id']}.zip"
  if not path.exists():
   pending=path.with_suffix('.partial')
   with pending.open('wb') as out:
    subprocess.run(['gh','api',f"repos/{REPO}/actions/artifacts/{artifact['id']}/zip"],env=ENV,stdout=out,check=True)
   digest=hashlib.sha256(pending.read_bytes()).hexdigest()
   assert 'sha256:'+digest==artifact['digest'],artifact['name']
   pending.rename(path)
  digest=hashlib.sha256(path.read_bytes()).hexdigest()
  assert 'sha256:'+digest==artifact['digest'] and path.stat().st_size==artifact['size_in_bytes']
  hashes.append({'artifact':artifact['name'],'path':str(path.relative_to(ROOT)),'sha256':digest,'bytes':path.stat().st_size})
 logs_path=directory/f"logs-attempt-{run['run_attempt']}.zip"
 if not logs_path.exists():
  pending=logs_path.with_suffix('.partial')
  with pending.open('wb') as out:
   subprocess.run(['gh','api',f"repos/{REPO}/actions/runs/{run_id}/logs"],env=ENV,stdout=out,check=True)
  pending.rename(logs_path)
 records.append({'workflow':workflow,'run_id':run_id,'qualified':True,'artifacts':hashes,'logs':{'path':str(logs_path.relative_to(ROOT)),'sha256':hashlib.sha256(logs_path.read_bytes()).hexdigest()}})
save(ROOT/'ci-inventory.json',{'schema_version':1,'commit':SHA,'scope':'CI job and artifact integrity only; performance/semantic release acceptance requires separate review.','workflows':records})
print('Complete CI workflows:',sum(r['qualified'] for r in records),'of',len(RUNS))
