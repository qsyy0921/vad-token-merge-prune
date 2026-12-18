"""Package only this run; full model and source video remain in place."""
from pathlib import Path
import json,hashlib,zipfile
root=Path(__file__).resolve().parents[1]
src=root/'outputs/binding'
result=json.loads((src/'analysis/audit.json').read_bytes())
assert result['runs']==221
assert (src/'REPORT.md').stat().st_size>1000
out=root/'binding_4090'/'results_4090.zip'
files=sorted(x for x in src.rglob('*') if x.is_file()and x.name not in ('compare_4090.html','raw.sha256'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
(src/'raw.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(src).as_posix()}\n'for p in files),encoding='utf8')
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for p in [*files,src/'raw.sha256']:z.write(p,p.relative_to(src).as_posix())
print('receipt',sha(out),out.stat().st_size,len(files))

