"""Reuse verified promotion outputs after the independent draft-lookup failure."""
from pathlib import Path
import hashlib,io,json,subprocess,tarfile,zipfile
ROOT=Path(__file__).resolve().parent
REPO='jacxishipping/JXAI2'
ARTIFACT=15895809601
DIGEST='5e4f3018feb3b86bde05590e33b8e434494e00d6cbfa865691b08b662b5b5de3'
SHA='bac79680ae7049f9cc230726d975fe25ef29f07e'
def api(path):return json.loads(subprocess.check_output(['gh','api',f'repos/{REPO}/{path}']))
a=api(f'actions/artifacts/{ARTIFACT}')
assert a['digest']=='sha256:'+DIGEST and not a['expired']
assert a['workflow_run']['id']==47438332613 and a['workflow_run']['head_sha']=='296d90151786fc0f40cf47279286e930564941a8'
jobs=api('actions/runs/47438332613/jobs?per_page=100')
steps={s['name']:s for j in jobs['jobs'] for s in j['steps']}
assert steps['Recover and verify the exact qualified source and evidence']['conclusion']=='success'
assert steps['Upload, verify, publish and reverify existing draft']['conclusion']=='failure'
data=subprocess.check_output(['gh','api',f'repos/{REPO}/actions/artifacts/{ARTIFACT}/zip'])
assert hashlib.sha256(data).hexdigest()==DIGEST and len(data)==a['size_in_bytes']
expected={'qualification.json','assets/SHA256SUMS','assets/source-manifest.json','assets/JXAI2-1.0.0-api-html.zip','assets/JXAI2-1.0.0-qualification.tar.gz',f'assets/JXAI2-{SHA}-source.tar.gz'}
with zipfile.ZipFile(io.BytesIO(data)) as z:
 assert set(z.namelist())==expected and len(z.namelist())==len(expected)
 for name in sorted(expected):
  p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb') as f:f.write(z.read(name))
q=json.loads((ROOT/'qualification.json').read_text())
assert q['commit']==SHA and q['status']=='qualified_for_publication_with_documented_limits'
assert q['rust_source_sha256']=='dfb1a7b98acbde076080d94b2e6e7a392b88ed5db32f5d13a5365e8ba4818094'
assets=ROOT/'assets'
lines=(assets/'SHA256SUMS').read_text().splitlines()
assert len(lines)==4
for line in lines:
 digest,name=line.split('  ',1)
 assert 'assets/'+name in expected and hashlib.sha256((assets/name).read_bytes()).hexdigest()==digest
with tarfile.open(assets/'JXAI2-1.0.0-qualification.tar.gz','r:gz') as t:
 files={m.name:t.extractfile(m).read() for m in t if m.isfile()}
 prefix='JXAI2-1.0.0-qualification/'
 assert files[prefix+'qualification.json']==(ROOT/'qualification.json').read_bytes()
 for line in files[prefix+'SHA256SUMS'].decode().splitlines():
  digest,name=line.split('  ',1);assert hashlib.sha256(files[prefix+name]).hexdigest()==digest
 inventory=json.loads(files[prefix+'ci-inventory.json'])
 assert inventory['commit']==SHA and len(inventory['workflows'])==8 and all(r['qualified'] for r in inventory['workflows'])
proof={'run_id':47438332613,'artifact_id':ARTIFACT,'artifact_sha256':DIGEST,'preparation_conclusion':'success','failed_independent_step':'Draft lookup by tag returned 404 before any upload. Recovery uses the known release ID and reuses the original verified prepared assets without rebuilding/repeating qualification campaigns.'}
(ROOT/'prepared-promotion.json').write_text(json.dumps(proof,indent=2)+'\n')
print('Recovered and byte-verified the six immutable prepared promotion files')
