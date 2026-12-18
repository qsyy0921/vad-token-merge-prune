"""Offline diagnostic. Match saved V5 token indices to annotated frame pairs after decoding."""
from whole_score import *
CONCEPTS={'O01':'人','O02':'自行车','O03':'滑板','P02':'躯干','P05':'腿','P06':'脚'}

def rectangle(b):
    # Native 856 x 480 frame mapped onto 27 x 15 spatial PMV positions.
    x0,y0,x1,y1=np.array(b,float)*np.array([27/856,15/480,27/856,15/480])
    assert x1>x0 and y1>y0
    xx,yy=np.arange(27),np.arange(15)
    w=np.maximum(0,np.minimum(xx+1,x1)-np.maximum(xx,x0))
    h=np.maximum(0,np.minimum(yy+1,y1)-np.maximum(yy,y0))
    return np.outer(h,w).ravel()/((x1-x0)*(y1-y0))

def coverage(base,rows):
    byvideo=defaultdict(list)
    for r in jl(DATA/'annotations.jsonl'):
        if r['kind']=='main':byvideo[r['video']].append(r)
    results=[]
    for v,records in sorted(byvideo.items()):
        masks={}
        for m in METHODS:
            N=rows[v,m]['visual_full']
            mask=np.ones(N,dtype=bool)
            if m!='full':
                mask[:]=False
                mask[np.load(base/'videos'/v/(m+'_indices.npy'),allow_pickle=False)]=True
            masks[m]=mask.reshape(-1,405)
        for r in records:
            t=r['time_group']
            f=r['frames']
            assert [a['frame'] for a in f]==rows[v,'full']['frame_indices'][2*t:2*t+2]
            for c in CONCEPTS:
                if any(c not in a['boxes_xyxy'] or a['labels'][c]!=1 for a in f):continue
                w=np.mean([rectangle(a['boxes_xyxy'][c]) for a in f],axis=0)
                assert abs(w.sum()-1)<1e-7
                for m in METHODS:
                    kept=float(w@masks[m][t])
                    results.append(dict(video=v,subject=r['subject'],action=r['source_action'],id=r['id'],t=t,
                        concept=c,method=m,coverage=kept,hit=int(kept>1e-9),half=int(kept>=.5-1e-9)))
    scores=[]
    for action in ('all','bicycle','running','skateboarding'):
        for m in METHODS:
            for c,z in CONCEPTS.items():
                g=defaultdict(list)
                for r in results:
                    if r['method']==m and r['concept']==c and (action=='all' or r['action']==action):
                        g[r['video']].append(r)
                if not g:continue
                stats={k:float(np.mean([np.mean([r[k] for r in rs]) for rs in g.values()])) for k in ('coverage','hit','half')}
                scores.append(dict(action=action,method=m,concept=c,region=z,videos=len(g),pairs=sum(map(len,g.values())),**stats))
    table(base/'coverage_detail.csv',results)
    table(base/'coverage.csv',scores)
    print('PMV region diagnostics',len(results),'observations',len(scores),'slices')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=DEFAULT)
    args=ap.parse_args()
    coverage(args.base,load(args.base,read(args.base/'reference.json')))
