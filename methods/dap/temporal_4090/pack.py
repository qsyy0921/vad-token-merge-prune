"""Export verified, compact results without duplicating the model or raw projection arrays."""
from pathlib import Path
import os,sys,json,hashlib,zipfile
home=Path(__file__).resolve().parent
root=home.parent/'outputs/temporal_4090'
segment=sys.argv[1]
assert segment in ('plans','decode')
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
if segment=='plans':
    names=['plans','diagnostics','supplement/plans','environment.json','selection_spec.json']
    assert len(list((root/'plans').glob('*.npz')))==100 and len(list((root/'supplement/plans').glob('*.npz')))==100
else:
    names=['primary','combined','logs','checks.csv','runs.json','videos','identity_review.json','supplement/identity_review.json',
           'supplement/videos','supplement/runs.json','supplement/checks.csv','pixel_summary.csv','pixel_check.csv','REPORT.md']
    assert json.loads((root/'combined/verified.json').read_bytes())['generated']==224
paths=[]
for name in names:
    q=root/name
    assert q.exists(),q
    paths.extend([p for p in sorted(q.rglob('*'))if p.is_file()and p.suffix!='.pid'] if q.is_dir()else[q])
manifest=root/(segment+'.sha256')
manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n'for p in paths),encoding='utf8')
dst=home/(segment+'.zip')
with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
    for f in [*paths,manifest]:z.write(f,f.relative_to(root).as_posix())
h=sha(dst)
print('HASH0',h[:32]);print('HASH1',h[32:]);print('BYTES',dst.stat().st_size,'FILES',len(paths))

