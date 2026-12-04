"""Publish only a complete, byte-verified existing draft for the accepted source."""
from pathlib import Path
import hashlib,json,os,subprocess
ROOT=Path(__file__).resolve().parent
REPO='jacxishipping/JXAI2'
SHA='bac79680ae7049f9cc230726d975fe25ef29f07e'
TAG='v1.0.0'
def api(path):return json.loads(subprocess.check_output(['gh','api',f'repos/{REPO}/{path}']))
def sha(data):return hashlib.sha256(data).hexdigest()
q=json.loads((ROOT/'qualification.json').read_text())
assert q['commit']==SHA and q['status']=='qualified_for_publication_with_documented_limits'
ref=api('git/ref/tags/'+TAG);tag=api('git/tags/'+ref['object']['sha'])
assert ref['object']['type']=='tag' and tag['object']['sha']==SHA and tag['object']['type']=='commit'
release=api('releases/469784419')
assert release['id']==469784419 and release['tag_name']==TAG
assert release['draft'] and not release['prerelease'] and release['target_commitish']==SHA
assets={p.name:p for p in (ROOT/'assets').iterdir() if p.is_file()}
assert len(assets)==5
# Never clobber an uploaded asset or silently replace a previous publication.
for a in release['assets']:
 assert a['name'] in assets and a['state']=='uploaded'
 data=subprocess.check_output(['gh','api','-H','Accept: application/octet-stream',f'repos/{REPO}/releases/assets/{a["id"]}'])
 assert data==assets[a['name']].read_bytes()
existing={a['name'] for a in release['assets']}
missing=[str(p) for name,p in assets.items() if name not in existing]
if missing:subprocess.run(['gh','release','upload',TAG,*missing,'--repo',REPO],check=True)
def verify(release):
 assert {a['name'] for a in release['assets']}==set(assets)
 result=[]
 for a in release['assets']:
  data=subprocess.check_output(['gh','api','-H','Accept: application/octet-stream',f'repos/{REPO}/releases/assets/{a["id"]}'])
  digest=sha(data)
  assert data==assets[a['name']].read_bytes() and len(data)==a['size'] and a['state']=='uploaded'
  if a.get('digest'):assert a['digest']=='sha256:'+digest
  result.append({'id':a['id'],'name':a['name'],'bytes':len(data),'sha256':digest,'browser_download_url':a['browser_download_url']})
 return result
verify(api('releases/469784419'))
subprocess.run(['gh','release','edit',TAG,'--draft=false','--latest','--repo',REPO],check=True)
release=api('releases/469784419')
assert not release['draft'] and not release['prerelease'] and release['published_at']
verified=verify(release)
record={'schema_version':1,'tag':TAG,'commit':SHA,'rust_source_sha256':q['rust_source_sha256'],'published':True,'all_asset_bytes_verified':True,'promotion_run_id':os.environ.get('GITHUB_RUN_ID'),'promotion_commit':os.environ.get('GITHUB_SHA'),'prepared_promotion':json.loads((ROOT/'prepared-promotion.json').read_text()),'release_id':release['id'],'published_at':release['published_at'],'release_url':release['html_url'],'assets':verified,'qualification':'JXAI2-1.0.0-qualification.tar.gz','scope':'All eight original exact-source gates passed. CI promotion recovered and independently reverified their immutable source/API/evidence artifacts, then verified every uploaded byte before and after stable publication. No numerical campaign or source build is relabelled as rerun by promotion.'}
(ROOT/'publication-verification.json').write_text(json.dumps(record,indent=2)+'\n')
print('Published and verified all five assets for',TAG,SHA)
