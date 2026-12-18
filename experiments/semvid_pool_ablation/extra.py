"""Summarize fixed-count subsets and post-hoc geometric coverage."""
from viewer import read_csv
from reference import *
import numpy as np
def main():
    items=[r for r in read_csv('per_video.csv') if r['scope']=='reviewed101']
    parts=[]
    for name in ['mean','mean_ds','patch','patch_ds']:
        for multi in [0,1]:
            sub=[x for x in items if x['method']==name and (int(x['subject_gt'])>1)==multi]
            def sumfield(k):return sum(int(x[k])for x in sub)
            parts.append(dict(method=name,subset=['single','multiple'][multi],n=len(sub),
                    **{k:sumfield(k) for k in ('object_exact','category_exact','tp','pred','gt')},
                    micro_f1=2*sumfield('tp')/(sumfield('pred')+sumfield('gt'))))
    table(HERE/'subject_counts.csv',parts)
    r=[x for x in read_csv('mask_coverage.csv') if int(x['scored'])]
    g=np.array([[int(x[k]) for k in ['mean_pixels','patch_pixels','all_pixels']]for x in r],dtype=np.int64)
    idx=np.random.default_rng(20261218).integers(0,len(r),size=(20000,len(r)))
    s=g[idx].sum(1)
    lo,hi=np.percentile((s[:,1]-s[:,0])*100/s[:,2],[2.5,97.5])
    d=g[:,1]-g[:,0]
    trace=read_csv('group_scores.csv')
    t={}
    for k in ['mean_score','patch_score','mean_budget','patch_budget']:
        arr=np.array([x[k] for x in trace],dtype=float)
        t[k]=dict(mean=float(arr.mean()),std=float(arr.std()),min=float(arr.min()),max=float(arr.max()))
    write(HERE/'diagnostics.json',dict(group_stats_all=t,scored_mask_delta=dict(up=int((d>0).sum()),down=int((d<0).sum()),same=int((d==0).sum()),
                                  delta_pp=100*d.sum()/g[:,2].sum(),lo95_pp=lo,hi95_pp=hi)))
if __name__=='__main__':main()
