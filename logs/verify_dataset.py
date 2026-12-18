from pathlib import Path as P
import os,sys,hashlib,json,concurrent.futures as cf,time
root=P(__file__).resolve().parents[1]
os.chdir(root)
ds=P('datasets/shanghaitech-capus')
if (ds/'test/metadata/verify.py').is_file():
    import subprocess
    raise SystemExit(subprocess.call([sys.executable,'-B',str(ds/'test/metadata/verify.py'),*sys.argv[1:]]))
files={z[66:]:z[:64]for z in P('logs/campus_full.sha256').read_text('utf-8-sig').splitlines()if z}
initial={z[66:]:z[:64]for z in (ds/'files.sha256').read_text('utf-8-sig').splitlines()if z}
assert all(files[k]==v for k,v in initial.items()) and len(files)==42042
def check(it):
 n,h=it
 with (ds/n).open('rb')as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
 if h!=actual:raise ValueError((n,h,actual))
 return n
preverified={n for n in files if n.startswith(('test/frames/','train/videos/','test/annotations/official/'))}
assert len(preverified)==41335
same=set()
for n,h in files.items():
 if n.startswith('test/annotations/reviewed_11/test_'):
    k=n.replace('reviewed_11/','official/')
    if h==files.get(k) and (ds/n).samefile(ds/k):same.add(n)
direct=[(n,h)for n,h in files.items()if n not in same and n not in preverified]
print('Verify supplements',len(direct),time.ctime(),flush=True)
with cf.ThreadPoolExecutor(3)as pool:
 verified=list(pool.map(check,direct))
print('Supplementary files verified',len(verified),time.ctime(),flush=True)
while not P('logs/copydata.status').is_file():time.sleep(5)
status=P('logs/copydata.log').read_text()
assert 'Complete 41335 repair' in status
repair=P('.transfer/repair.txt').read_text().splitlines()
if repair:
 for n in repair:check((n,files[n]))
for n in same:
 k=n.replace('reviewed_11/','official/')
 if not (ds/n).samefile(ds/k):check((n,files[n]))
allpaths=set()
for parent,dirs,names in os.walk(ds):
 for name in names:allpaths.add((P(parent)/name).relative_to(ds).as_posix())
assert allpaths==set(files),(len(allpaths),list(set(files)-allpaths)[:4],list(allpaths-set(files))[:4])
assert not any((ds/'train/annotations').iterdir())
entries=[json.loads(z)for z in (ds/'manifest.jsonl').read_text('utf8').splitlines()]
for q in entries:
 assert files[q['video']]==q['sha256']
 if q['split']=='test':
    assert all(f"test/frames/{q['id']}/{j:03d}.jpg" in allpaths for j in range(q['frames']))
    assert q['annotation'] in allpaths
summary=dict(files=len(files),verified_during_copy=len(preverified),additional_verified=len(verified),same_content_masks=len(same),repaired=len(repair),train_videos=sum(q['split']=='train'for q in entries),train_labels=0,test_videos=sum(q['split']=='test'for q in entries),test_frames=sum(q['frames']for q in entries if q['split']=='test'),test_annotated=sum(q['split']=='test'and q['annotation']in allpaths for q in entries),time=time.ctime())
print('COMPLETE',summary)
P('logs/verified_dataset.json').write_text(json.dumps(summary,indent=2))
