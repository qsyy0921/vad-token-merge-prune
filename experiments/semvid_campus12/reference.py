"""Build a separate 12-class evaluation reference. Never imported by the inference worker."""
import json,csv,os
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
def load(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def rows(f):
    return [json.loads(s) for s in f.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def table(f,rr):
    if not rr:return
    with f.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rr[0]))
        w.writeheader();w.writerows(rr)
def make():
    base=Path(os.environ.get('CAMPUS_ROOT','F:/基于语义的token压缩/shanghaitech-capus'))
    an=base/'test/annotations'
    rev=an/'reviewed_11'
    gt=rev/'ground_truth'
    byv=load(gt/'by_video.json')
    dup=load(gt/'duplicate_group.json')['same_content']
    assert dup==['08_0058','08_0158']
    omit=load(gt/'exclusions.json')
    refs={v:dict(reviewed=cl is not None,scored=cl is not None,duplicate=(v==dup[1]),excluded=omit.get(v,''),actors={},labels=list(cl or [])) for v,cl in byv.items()}
    for a in rows(gt/'objects.jsonl'):
        ref=refs[a['视频编号']]
        p=a['对象ID']
        assert p not in ref['actors']
        ref['actors'][p]=dict(desc=a['识别描述'],clothes=a['穿着外貌'],route=a['轨迹'],equipment=a['关联物'],frame=a['代表帧'],labels=[],source='reviewed_11')
    for a in rows(gt/'subject_actions.jsonl'):
        refs[a['视频']]['actors'][a['主体']]['labels'].append(a['类别'])
    assert len(refs)==107 and sum(x['reviewed'] for x in refs.values())==101
    for ref in refs.values():
        assert set(ref['labels'])=={l for a in ref['actors'].values() for l in a['labels']}
    add={'03_0036':'P01','04_0010':'P01','04_0012':'P03'}
    with (an/'supplementary/C-ShT/C-ShT-13/videos.csv').open(encoding='utf-8-sig') as f:
        assert {r['video_id'] for r in csv.DictReader(f) if 'loitering' in r['labels'].split('|')}==set(add)
    for v,pid in add.items():
        raw=load(rev/'object_annotations/annotations'/(v+'.json'))
        ps=[a for a in raw['对象'] if a['身份']=='非计分对象']
        assert len(ps)==1 and ps[0]['对象ID']==pid
        a=ps[0];r=refs[v];assert pid not in r['actors']
        r['scored']=True;r['labels'].append('loitering');r['excluded']=''
        r['actors'][pid]=dict(desc=a['识别描述'],clothes=a['穿着外貌'],route=a['轨迹'],equipment={},frame=a['可见证据帧'][len(a['可见证据帧'])//2],
              labels=['loitering'],source='C-ShT + archived trajectory',frames=a['可见证据帧'])
    assert (sum(x['scored'] for x in refs.values()),sum(len(r['actors']) for r in refs.values()),sum(len(a['labels']) for r in refs.values() for a in r['actors'].values()))==(103,150,161)
    write(HERE/'reference12.json',refs)
    table(HERE/'supplement_loitering.csv',[dict(video=v,id=p,**refs[v]['actors'][p]) for v,p in add.items()])
    print('reference',len(refs),sum(x['scored'] for x in refs.values()),Counter(l for r in refs.values() for a in r['actors'].values() for l in a['labels']))
if __name__=='__main__':make()
