"""Recover the immutable source/API outputs and independently verify source bytes."""
from pathlib import Path
import gzip,hashlib,io,json,subprocess,sys,tarfile,zipfile
ROOT=Path(__file__).resolve().parent
REPO=Path.cwd()
sys.path.insert(0,str(REPO/'scripts'))
from package_snapshot import verify_archive,source_sha
SHA='bac79680ae7049f9cc230726d975fe25ef29f07e'
def digest(data):return hashlib.sha256(data).hexdigest()
out=ROOT/'assets';out.mkdir(exist_ok=False)
for a in json.loads((ROOT/'source-reproduction/artifacts.json').read_text())['artifacts']:
 p=ROOT/'source-reproduction/archives'/f"{a['id']}.zip"
 assert digest(p.read_bytes())==a['digest'].removeprefix('sha256:')
 with zipfile.ZipFile(p) as z:
  if a['name'].startswith('api-html'):
   page=z.read('rci_runtime/index.html').decode()
   assert '1.0.0' in page and 'Integrating the Rust SDK' in page
   (out/'JXAI2-1.0.0-api-html.zip').write_bytes(p.read_bytes())
  else:
   m=json.loads(z.read('manifest.json'));data=z.read(m['archive']);tar=gzip.decompress(data)
   assert m['commit']==SHA and m['workspace_version']=='1.0.0'
   assert digest(data)==m['archive_sha256'] and digest(tar)==m['tar_sha256']
   entries={}
   for row in subprocess.check_output(['git','ls-tree','-rz','--full-tree',SHA]).split(b'\0'):
    if row:
     metadata,name=row.split(b'\t',1);mode,kind,git_sha=metadata.decode().split()
     assert kind=='blob';entries[name.decode()]=(mode,git_sha)
   files=verify_archive(tar,'JXAI2-'+SHA+'/',entries)
   assert len(files)==m['tracked_files']==493 and source_sha(files)==m['rust_source_sha256']
   (out/m['archive']).write_bytes(data)
   (out/'source-manifest.json').write_bytes(z.read('manifest.json'))
   proof={'schema_version':1,'commit':SHA,'rust_source_sha256':m['rust_source_sha256'],'workspace_version':'1.0.0','tracked_files':493,'archive_sha256':m['archive_sha256'],'verification':'Source ZIP digest verified against GitHub metadata; compressed/tar hashes match original manifest; all 493 tracked blobs/kinds/executable modes and source fingerprint independently verified from exact candidate Git inventory. Generated API HTML version/guide also checked.'}
(ROOT/'source-artifact-verification.json').write_text(json.dumps(proof,indent=2)+'\n')
base='65a1b91fcafa10f26baf4d13ea12f2a05c4141dc'
with tarfile.open(fileobj=io.BytesIO(subprocess.check_output(['git','archive',base])),mode='r:') as t:
 old_files={m.name:t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
quality=json.loads((REPO/'docs/qualification/stories260k-heldout-quality.json').read_text())
assert source_sha(old_files)==quality['rust_source_sha256']
changed=subprocess.check_output(['git','diff','--name-only','cbd00ad',SHA,'--','crates'],text=True).splitlines()
assert changed==['crates/rci-runtime/README.md']
review={'schema_version':1,'candidate':SHA,'performance_baseline':'cbd00adc3b1bb1e3abc404a2da9f52a705dbf97c','changed_crate_files_since_performance_baseline':changed,'unsafe_modules_unchanged':[],'reused_quality_report':{'path':'docs/qualification/stories260k-heldout-quality.json','sha256':digest((REPO/'docs/qualification/stories260k-heldout-quality.json').read_bytes()),'rust_git_commit':base,'rust_source_sha256':source_sha(old_files),'source_identity_verified_from_committed_inventory':True},'scope':'Source inspection and historical evidence reuse; not a repeat of mathematical/quality measurements.'}
for record in json.loads((REPO/'docs/qualification/unsafe-review.json').read_text())['modules']:
 actual=digest((REPO/record['path']).read_bytes());assert actual==record['sha256']
 review['unsafe_modules_unchanged'].append({'path':record['path'],'sha256':actual})
(ROOT/'source-review.json').write_text(json.dumps(review,indent=2)+'\n')
issues=subprocess.check_output(['gh','api','repos/jacxishipping/JXAI2/issues?state=open&per_page=100'])
# Pull requests are not defect reports. Preserve actual open issues for review.
issues=[r for r in json.loads(issues) if 'pull_request' not in r]
(ROOT/'open-issues.json').write_text(json.dumps(issues,indent=2)+'\n')
print('Recovered original source/API assets and independently verified all source/reuse identities')
