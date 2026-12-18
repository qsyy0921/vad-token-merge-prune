"""Object association on sparse boxes. No detector, learned tracker or pretrained ReID model."""
from collections import defaultdict,Counter
import itertools,hashlib
from campus import ROOT,D,CFG,read,jl,dump,table,seed
from whole_coverage import rectangle
import numpy as np
LOCAL=ROOT/'results'/'binding'
STORE=ROOT/'outputs'/'binding'
MULTI=['01_0026','03_0033','04_0046','05_0017','05_0023','07_0006','07_0049']
LAYER_NAMES=['pmv','ds8','ds16','ds24']
MODES={'pmv':[0],'ds8':[1],'ds16':[2],'ds24':[3],'deepstack':[1,2,3],'joint':[0,1,2,3]}
GRID=405
def regions():
    """Two independent panels. Do not combine duplicates across the panels."""
    data=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for q in jl(D/'annotations.jsonl'):
        if q['kind']!='main' or any('O01'not in x['boxes_xyxy'] for x in q['frames']):continue
        r=dict(video=q['video'],subject=q['subject'],time_group=q['time_group'],id=q['id'],
            frames=[f['frame']for f in q['frames']],boxes=[f['boxes_xyxy']['O01']for f in q['frames']])
        data['main'][r['video']][r['time_group']].append(r)
    for i,q in enumerate(jl(D/'binding_pairs.jsonl')):
        assert q['video']in MULTI and len(q['frames'])==len(q['boxes'])==2
        q=dict(q,id='d%03d'%(i+1))
        data['multi'][q['video']][q['time_group']].append(q)
    for panel,group in data.items():
        for v,ts in group.items():
            for t,rr in ts.items():
                for r in rr:
                    for x,y,u,w in r['boxes']:assert 0<=x<u<=856 and 0<=y<w<=480
                assert len(set(r['subject'] for r in rr))==len(rr)
                assert len(set(tuple(r['frames'])for r in rr))==1
                # No sorting by label or persistent order in tracker.
                rr.sort(key=lambda r:(np.mean([b[0]+b[2]for b in r['boxes']]),r['boxes'][0][1]))
    return data
def normalized(x,axis=-1):
    return x/np.maximum(np.linalg.norm(x,axis=axis,keepdims=True),1e-8)
def weights(boxes):
    return np.mean([rectangle(b)for b in boxes],axis=0).astype('float32')
def bands(boxes):
    def sub(a,b):
        return weights([[x,y+(t-y)*a,u,y+(t-y)*b] for x,y,u,t in boxes])
    return np.stack([weights(boxes),sub(.12,.54),sub(.54,.94)])
def center(boxes):
    a=np.asarray(boxes,dtype=float)
    return ((a[:,:2]+a[:,2:])*.5).mean(0)
def descriptor(tokens,boxes):
    # tokens [streams,405,C]. Per-stream centering avoids comparing background offsets.
    a=np.asarray(tokens,np.float32)
    assert a.ndim==3 and a.shape[1]==405
    a=normalized(a-a.mean(axis=1,keepdims=True))
    return normalized(bands(boxes)@a)
def affinity(x,y):
    a=(x*y).sum(-1)
    return a@np.array([.4,.35,.25])
def assign(scores):
    """Exact one-to-one assignment for the small cohorts, no SciPy dependency."""
    scores=np.asarray(scores)
    nr,nc=scores.shape
    assert max(nr,nc)<=7
    if nr>nc:return [(j,i)for i,j in assign(scores.T)]
    if not nr:return []
    return list(enumerate(max(itertools.permutations(range(nc),nr),key=lambda p:sum(scores[i,j]for i,j in enumerate(p)))))
def comparison(est,truth):
    return float(sum(k==v for k,v in zip(est,truth))/len(truth))
def retrieval(panel,v,ts,feats,modes):
    """Closed-set identification in pairs of annotated times. Same gallery for every stream."""
    out=[]
    for t,u in itertools.combinations(sorted(ts),2):
        src,dst=ts[t],ts[u]
        if min(len(src),len(dst))<2:continue
        truth=[(i,j)for i,a in enumerate(src)for j,b in enumerate(dst)if a['subject']==b['subject']]
        if len(truth)<2:continue
        sims=np.array([[affinity(feats[a['id']],feats[b['id']])for b in dst]for a in src])
        motion=np.array([[-np.linalg.norm(center(a['boxes'])-center(b['boxes'])) for b in dst]for a in src])
        banks={'position':motion,**{k:sims[:,:,ix].mean(2)for k,ix in modes.items()}}
        for k,mat in banks.items():
            pairs=set(assign(mat))
            for i,j in truth:
                win=mat[i,j];neg=np.delete(mat[i],j)
                top=float(win==max(mat[i]))/np.sum(mat[i]==max(mat[i]))
                out.append(dict(panel=panel,video=v,from_t=t,to_t=u,dt=u-t,subject=src[i]['subject'],
                    method=k,n_gallery=len(dst),chance=1/len(dst),top1=top,one_to_one=int((i,j)in pairs),
                    auc=float(((win>neg)+.5*(win==neg)).mean()),positive=win,hard_negative=max(neg)))
    return out
def by_video(rr,key):
    a=defaultdict(list)
    for q in rr:a[q['video']].append(float(q[key]))
    return {v:np.mean(s) for v,s in a.items()}
def ci(x):
    a=np.array(list(x),float)
    if not len(a):return ('','','')
    if len(a)==1:return float(a[0]),'',''
    boot=np.random.default_rng(61127).choice(a,(10000,len(a))).mean(1)
    return a.mean(),*np.quantile(boot,[.025,.975])
def aggregate_id(rows,dest):
    table(dest/'retrieval.csv',rows)
    summary=[]
    for panel in sorted({r['panel']for r in rows}):
        for scope,pred in [('all',lambda r:True),('gap2plus',lambda r:r['dt']>=2)]:
            z=[r for r in rows if r['panel']==panel and pred(r)]
            for method in sorted(set(r['method']for r in z)):
                rr=[r for r in z if r['method']==method]
                stats={};base='pmv' if any(r['method']=='pmv'for r in z)else 'position'
                for metric in ['top1','one_to_one','auc','chance']:
                    s=by_video(rr,metric)
                    stats[metric]=float(np.mean(list(s.values())))
                    if metric=='top1':
                        b=by_video([r for r in z if r['method']==base],metric)
                        delta,lo,hi=ci(s[v]-b[v]for v in sorted(s))
                summary.append(dict(panel=panel,scope=scope,method=method,queries=len(rr),videos=len(s),**stats,
                                    reference=base,delta=delta,low=lo,high=hi))
    table(dest/'retrieval_summary.csv',summary)
    return summary
