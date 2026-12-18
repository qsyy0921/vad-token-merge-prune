"""Immutable source images, audited ROI tables and split-by-scene sampling."""
from pathlib import Path
import os, json, csv, hashlib, math, random, collections
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"data"
OUT=ROOT/"outputs"/os.getenv("PMV_RUN","main")
CFG=json.loads((ROOT/"configs/default.json").read_text())
DS=Path(os.getenv("CAMPUS_PATH",CFG['dataset']))
MODEL=os.getenv('PMV_MODEL',CFG['model'])
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def jl(p):
    with open(p,encoding='utf-8-sig') as f:
        return [json.loads(x) for x in f if x.strip()]
def dump(p, obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,default=lambda a:a.item()),'utf8')
    tmp.replace(p)
def table(p, rows):
    if not rows:return
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def seed(*k):
    return int.from_bytes(hashlib.sha256(repr((CFG['seed'],*k)).encode()).digest()[:4],"little")
def xyunion(boxes):
    b=np.asarray(boxes)
    return [*b[:,:2].min(0).tolist(),*b[:,2:].max(0).tolist()]
def image(v,n):
    with Image.open(DS/f'testing/frames/{v}/{n:03d}.jpg')as im:
        assert im.size==(856,480)
        return im.convert('RGB')
def get_frames(v,ns):
    return [image(v,k)for k in ns]
def rescale(images,grid):
    return np.stack([np.asarray(im.resize((32*grid[0],32*grid[1]),Image.Resampling.BICUBIC))for im in images])
def crop(images,boxes,cues):
    """One fixed window for both frames. Keep the action in the same coordinate system."""
    x,y,u,v=xyunion(list(boxes)+list(cues))
    side=min(480,max(CFG['min_context'],math.ceil(1.42*max(u-x,v-y))))
    l=min(max(0,round((u+x-side)/2)),856-side)
    t=min(max(0,round((v+y-side)/2)),480-side)
    assert l<=x and t<=y and l+side>=u and t+side>=v, (l,t,side,boxes)
    local=[[b[0]-l,b[1]-t,b[2]-l,b[3]-t]for b in boxes]
    return [im.crop((l,t,l+side,t+side))for im in images],local,(side,side)
def overlap(boxes,grid,size=(856,480),mode='area'):
    """Row-major PMV grid. Use the TWO boxes independently, never the swept rectangle."""
    gx,gy=grid
    w,h=size
    X=np.arange(gx);Y=np.arange(gy)
    parts=[]
    for a,b,c,d in boxes:
        assert 0<=a<c<=w and 0<=b<d<=h, (size,(a,b,c,d))
        x,u=a*gx/w,c*gx/w
        y,v=b*gy/h,d*gy/h
        if mode=='center':
            A=(x<=X+.5)&(X+.5<u)
            B=(y<=Y+.5)&(Y+.5<v)
        else:
            A=np.maximum(0,np.minimum(X+1,u)-np.maximum(X,x))
            B=np.maximum(0,np.minimum(Y+1,v)-np.maximum(Y,y))
        parts.append(np.outer(B,A).ravel().astype('float32'))
    ans=np.mean(parts,axis=0)
    return (ans>0).astype('float32') if mode in ('any','center') else ans
def pool(s,w):
    if w.sum()<=0:return None
    return float(s@w/w.sum())
def sample_time(meta):
    return np.rint(np.linspace(0,meta['frames']-1,int(meta['frames']/meta['fps']*CFG['fps']))).astype(int).tolist()
def box_inner(b,frac=.65):
    x,y,u,v=b;dx=(u-x)*(1-frac)/2;dy=(v-y)*(1-frac)/2
    return [x+dx,y+dy,u-dx,v-dy]
def other_part(r,c):
    # A torso interior cannot serve as a leg control when the centered point is in the leg.
    other='P05' if c=='P02' else 'P02'
    out=[]
    for f in r['frames']:
        b=f['boxes_xyxy'].get(other)
        if b is None:return None
        a=box_inner(b,.48)
        z=f['boxes_xyxy'][c]
        if min(a[2],z[2])>max(a[0],z[0]) and min(a[3],z[3])>max(a[1],z[1]):return None
        out.append(a)
    return out

class Campus:
    def __init__(self):
        self.folds=read(D/'folds.json')
        self.group={r['id']:r['held_out_fold']for r in self.folds['membership']if r['usable']}
        self.meta={r['id']:r for r in jl(DS/'video_manifest.jsonl')if r['split']=='testing'}
        self.rows={r['id']:r for r in jl(D/'annotations.jsonl')}
        self.bg=jl(D/'background.jsonl')
        self.bind=jl(D/'binding_negatives.jsonl')
        self.questions={q['id']:q['question']for q in read(D/'concepts.json')}
        with (D/'screened.csv').open(encoding='utf-8-sig',newline='')as f:
            self.screen={(r['id'],r['concept']):r for r in csv.DictReader(f)}
        assert len(self.screen)==2780 and len(self.rows)==394 and len(self.group)==100
        for v in self.folds['membership']:
            assert self.meta[v['id']]['sha256']==v['sha256']
        for r in self.rows.values():
            v=r['video']
            assert self.group[v]==r['fold']
            i=r['time_group']*2
            assert sample_time(self.meta[v])[i:i+2]==[f['frame'] for f in r['frames']]
        for (k,c),s in self.screen.items():
            r=self.rows[k]
            assert r['video']==s['video'] and r['fold']==s['fold']
            assert r['pair_labels'][c]==s['label']+'/'+s['label']
            for j in range(2):
                f=r['frames'][j]
                q=c if s['type']!='subject_absence' else 'O01'
                assert json.loads(s[f'frame{j+1}_xyxy'])==(f['boxes_xyxy'].get(q)or f['suggested_regions_xyxy'][q])
    def verify(self):
        h=read(D/'frames_sha.json')
        assert len(h)==606
        for path,sha in h.items():
            assert hashlib.sha256((DS/path.replace('test/','testing/')).read_bytes()).hexdigest()==sha,path
        return len(h)
    def key(self,k):
        r=self.rows[k]
        return r['video'],tuple(f['frame'] for f in r['frames'])
    def boxes(self,k,c):
        r=self.screen[k,c]
        return [json.loads(r[f'frame{n}_xyxy'])for n in (1,2)]
    def examples(self,c):
        data=[]
        def add(k,y,boxes,kind,cues=None):
            v,ns=self.key(k)
            data.append(dict(id=k,video=v,frames=ns,fold=self.group[v],c=c,y=y,boxes=boxes,cues=cues or boxes,kind=kind))
        for (k,p),t in self.screen.items():
            if p!=c:continue
            r=self.rows[k]
            b=self.boxes(k,c)
            person=[f['boxes_xyxy']['O01']for f in r['frames']]
            cues=person if c.startswith(('R','S'))or c in ('O02','O03') else b
            add(k,int(t['label']),b,t['type'],cues)
            if c in ['P02','P05','P06']and t['label']=='1':
                other='P05'if c=='P02'else'P02'
                if (k,other)in self.screen:
                    z=other_part(r,c)
                    if z is not None:add(k,0,z,'other_part')
        if c=='O01':
            for bg in self.bg:add(bg['parent_id'],0,[bg['box_xyxy']]*2,'background')
        if c[0]=='R':
            # Easy negatives are NEVER reported as the same-object test.
            eq='O02'if c=='R01'else'O03'
            for (k,q),s in self.screen.items():
                if q==eq and s['type']=='subject_absence'and self.rows[k]['pair_labels'][c]=='0/0':
                    if c=='R06'and (k,'P06')not in self.screen:continue
                    b=self.boxes(k,'P06' if c=='R06' else eq)
                    add(k,0,b,'easy_no_equipment',self.boxes(k,eq) if c!='R06'else b)
        return data
    def calibration(self,c,held,shots=16):
        # Draw one example per distinct source video within each sign, no frame duplication.
        # Use the same rider/negative pool for O02 and R01 (also O03/R05 where possible).
        candidates=[r for r in self.examples(c) if r['fold']!=held and r['kind']!='same_object_negative']
        if c in ['O02','O03']:
            relation={'O02':'R01','O03':'R05'}[c]
            candidates=[r for r in candidates if not r['y'] or (r['id'],relation)in self.screen and self.screen[r['id'],relation]['label']=='1']
        key={'R01':'O02','R05':'O03'}.get(c,c)
        by={i:collections.defaultdict(list)for i in (1,0)}
        for r in candidates:by[r['y']][r['video']].append(r)
        n=min(shots,*[len(v)for v in by.values()])
        assert n>0,(c,held)
        chosen=[]
        for y,groups in by.items():
            # Prefer a visible, large target within the video. Never select by model score.
            vids=sorted(groups,key=lambda v:seed(held,key,v,y))
            for v in vids[:n]:
                def rank(r):
                    scoreboxes=self.boxes(r['id'],key)if y and key in ['O02','O03']and (r['id'],key)in self.screen else r['boxes']
                    return (min((b[2]-b[0])*(b[3]-b[1]) for b in scoreboxes),r['id'])
                chosen.append(max(groups[v],key=rank))
        assert all(r['video']not in {v for v,g in self.group.items()if g==held}for r in chosen)
        return chosen
if __name__=='__main__':
    d=Campus()
    print("verified",d.verify())
    for h in 'BAC':
        print(h,{c:len(d.calibration(c,h))//2 for c in d.questions})
