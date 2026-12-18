from pathlib import Path as P
import os,json,sys
root=P(__file__).resolve().parents[1]
src=root/'datasets/shanghaitech-capus'
p=root/'methods/dap'
out=p/'inputs/shanghaitech-campus'
def link(a,b):
    a.parent.mkdir(parents=True,exist_ok=True)
    if not a.is_symlink():a.symlink_to(os.path.relpath(b,a.parent),target_is_directory=b.is_dir())
    assert a.resolve()==b.resolve()
link(out/'testing/frames',src/'test/frames')
link(out/'testing/videos',src/'test/videos')
link(out/'training/videos',src/'train/videos')
link(out/'testing/annotations',src/'test/annotations')
link(out/'training/annotations',src/'train/annotations')
for k in ['test_frame_mask','test_pixel_mask']:link(out/'testing'/k,src/'test/mask'/k)
for part in ('mask','mask_official','reviewed_11'):link(out/'testing'/part,src/'test'/part)
link(out/'prompts/v5.txt',src/'test/prompts/prompt_v5.txt')
records=[json.loads(s)for s in (src/'test/metadata/manifest.jsonl').read_text('utf8').splitlines()]
assert sum(r['split']=='test'for r in records)==107
assert sum(r['split']=='train'for r in records)==330
with (out/'video_manifest.jsonl').open('w')as f:
    for q in records:
        a=q['split'];b={'test':'testing','train':'training'}[a]
        for k,z in q.items():
            if isinstance(z,str) and z.startswith(a+'/'):q[k]=b+z[len(a):]
        q['split']=b
        f.write(json.dumps(q,ensure_ascii=False)+'\n')
sys.path.insert(0,str(p/'src'))
os.environ['CAMPUS_PATH']=str(out)
from campus import Campus,DS
d=Campus()
print('Experiment index:',DS,len(d.meta),len(d.group),len(d.rows),len(d.screen))
assert len(d.meta)==107 and len(d.group)==100
print('Prompt parity:',(out/'prompts/v5.txt').read_bytes()==(p/'data/v5.txt').read_bytes())
page=(p/'results/running3/explore.html').read_text('utf8')
start=page.index('"base":"file:///F:/')+8
end=page.index('"',start)
page=page[:start]+'../../datasets/shanghaitech-capus/test/frames'+page[end:]
assert '"base":"../../datasets/shanghaitech-capus/test/frames"'in page
(p/'explore.html').write_text(page)
print('Offline viewer generated')
