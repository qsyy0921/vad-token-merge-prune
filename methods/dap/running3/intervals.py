"""Paired resampling by video. Motion comparisons are useful because optical change alone retains people."""
from pathlib import Path
import sys, csv, collections
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from campus import table
R=ROOT/'results/running3'
if not (R/'diagnostics').is_dir():R=ROOT/'outputs/running3'
O=R/'diagnostics'
def tab(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    rng=np.random.default_rng(61127)
    results=[]
    def delta(metric,domain,k,a,b):
        ids=sorted(a.keys()&b.keys());d=np.array([a[v]-b[v]for v in ids])
        ix=rng.integers(len(ids),size=(10000,len(ids)))
        lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
        results.append(dict(metric=metric,vs=domain,budget=k,n=len(ids),delta=d.mean(),low=lo,high=hi,
                            better=int(np.sum(d>1e-7)),worse=int(np.sum(d< -1e-7))))
    def array(z):return {v:float(np.mean(q))for v,q in z.items()if q}
    cov=tab('coverage')
    for k in ['101','202']:
        for c in ['O01','P05','P06','P02']:
            z=collections.defaultdict(lambda:collections.defaultdict(list))
            for q in cov:
                if q['concept']==c and q['budget']==k:z[q['method']][q['video']].append(float(q['coverage']))
            for name in ['semantic','static','motion','joint','shift','track','eventflat']:
                delta(c,name,k,array(z['event']),array(z[name]))
    scores=collections.defaultdict(dict)
    for q in tab('times'):
        if q['within']:scores[q['method']][q['video']]=float(q['within'])
    for q in tab('ablation'):
        if q['within'] and q['budget']=='202' and q['variant']!='event':scores[q['variant']][q['video']]=float(q['within'])
    for k in sorted(scores):
        if k!='event':delta('within_auc',k,'',scores['event'],scores[k])
    table(O/'paired_diagnostics.csv',results)
    ids=tab('track_videos')
    diff=[]
    for thr in ['0.1','0.3','0.5']:
        g=[q for q in ids if q['min_iou']==thr]
        def counts(m):
            return np.array([[2*int(q['same']),int(q['links'])+int(q['adjacent_gt'])]for q in sorted(g,key=lambda a:a['video'])if q['method']==m])
        a,b=counts('track'),counts('spatial_id')
        ix=rng.integers(len(a),size=(10000,len(a)))
        def f(x):return x[...,0]/np.maximum(1,x[...,1])
        d=f(a[ix].sum(1))-f(b[ix].sum(1))
        l,h=np.quantile(d,[.025,.975])
        diff.append(dict(min_iou=thr,n=len(a),delta=f(a.sum(0))-f(b.sum(0)),low=l,high=h))
    table(O/'paired_track.csv',diff)
if __name__=='__main__':main()
