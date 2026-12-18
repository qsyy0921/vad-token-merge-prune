from pathlib import Path
import os,sys,hashlib,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from campus import CFG,DS,read,jl,get_frames,rescale,sample_time,dump,table
import numpy as np
OUT=ROOT/'outputs/temporal_4090'
G=(27,15)
DEV=('01_0026','03_0033','04_0046','05_0017','05_0023','07_0006','07_0049')
def cohort():
    folds={r['id']:r['held_out_fold'] for r in read(ROOT/'data/folds.json')['membership'] if r['usable']}
    meta={r['id']:r for r in jl(DS/'video_manifest.jsonl') if r['split']=='testing'}
    assert len(folds)==100 and len(meta)==107
    return folds,meta
def frames(m):
    ns=sample_time(m)
    return ns+ns[-1:]*(len(ns)%2)

from policy import CUES,METHODS,K
from collections import defaultdict
from bind_core import regions,weights,by_video,ci
from bind_local import tab,weights_x
A=OUT/'diagnostics'
def average(x):return float(np.mean(list(x)))
def auc(y,x):
    d=x[y,None]-x[None,~y]
    return float((d>0).mean()+.5*(d==0).mean())
def ap(y,x):
    # Average precision at block ends, to handle ties.
    i=np.argsort(-x,kind='stable')
    ends=np.nonzero(np.r_[x[i][1:]!=x[i][:-1],True])[0]
    tp=np.cumsum(y[i])[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/y.sum())
def load(v):
    with np.load(OUT/'plans'/f'{v}.npz') as data:
        trace={k:data[k]for k in ['semantic','motion','strength','ns','edges','local','link','activity']}
        pick={(m,k):np.unpackbits(data[f'{m}_{k}'],axis=1,count=405,bitorder='little').astype(bool) for k in K for m in METHODS}
    return trace,pick
def pixel_map(v,ns,b):
    mm=np.load(DS/f'testing/test_pixel_mask/{v}.npy',mmap_mode='r')
    assert mm.shape[1:]==(480,856)
    area=np.zeros((len(ns)//2,405),'f')
    for j,n in enumerate(ns):
        y=(mm[n]>0).reshape(15,32,856).sum(1,dtype=np.float32)
        area[j//2]+=(y@b.T).ravel()
    return area
def assoc(v,g):
    # Evaluate one-step correspondences on unambiguous annotated cell centres.
    with np.load(OUT/'maps'/f'{v}.npz')as a:
        fw,bw,to,back=[a[k]for k in ('fw','bw','front','back')]
    good=(np.take_along_axis(back,to,axis=1)==np.arange(405))&(fw[...,0]>.2)&(fw[...,0]-fw[...,1]>.02)
    good&=np.take_along_axis(bw[...,0]-bw[...,1],to,axis=1)>.02
    yy,xx=np.mgrid[0:15,0:27];x=(xx.ravel()+.5)*856/27;y=(yy.ravel()+.5)*480/15
    def cells(rows):
        ww=[]
        for row in rows:
            l,u,r,d=np.mean(row['boxes'],axis=0)
            ww.append((x>=l)&(x<r)&(y>=u)&(y<d))
        masks=np.array(ww)
        return {q['subject']:masks[i]&(masks.sum(0)==1)for i,q in enumerate(rows)}
    out=[]
    for t in sorted(g):
        if t+1 not in g:continue
        start,end=cells(g[t]),cells(g[t+1])
        pool=np.where(good[t])[0]
        if len(pool)<2:continue
        perm=to[t].copy();perm[pool]=np.roll(perm[pool],len(pool)//2)
        for sid,src in start.items():
            if sid not in end or not src.any() or not end[sid].any():continue
            dst=end[sid];ok=src&good[t]
            out.append(dict(video=v,pair=t,subject=sid,available=int(src.sum()),accepted=int(ok.sum()),
              correct=int(dst[to[t,ok]].sum()),stationary=int(dst[ok].sum()),shuffled=int(dst[perm[ok]].sum())))
    return out
def main():
    A.mkdir(parents=True,exist_ok=True)
    folds,meta=cohort()
    truth=defaultdict(dict)
    for r in tab(ROOT/'data/binding_events.csv'):
        a=(r['label'],int(r['start']),int(r['end']))
        assert truth[r['video']].setdefault(r['event'],a)==a
    assert set(truth)==set(folds) and sum(map(len,truth.values()))==160
    areas=regions()['multi'];B=weights_x().astype('f')
    labels=list(CUES)
    rows=[];video=[];per_event=[];boxes=[];traj=[];sums=[]
    for i,v in enumerate(sorted(folds),1):
        p,z=load(v); ns=p['ns'].reshape(-1,2);t=len(ns)
        assert p['ns'].tolist()==frames(meta[v])
        for (m,k),u in z.items():
            assert u.sum()==t*k and np.all(u.sum(1)>0) and u.shape==(t,405)
        active=defaultdict(lambda:np.zeros(t,bool))
        for eid,(c,lo,hi) in sorted(truth[v].items()):
            y=((lo<=ns)&(ns<=hi)).any(1)
            active[c]|=y
            duration=(hi-lo+1)/meta[v]['fps']
            for k in K:
                rec=dict(video=v,event=eid,label=c,start=lo,end=hi,seconds=duration,short=int(duration<=1),pairs=int(y.sum()),T=t,k=k)
                for m in ('change','temporal','shift'):
                    quota=z[m,k].sum(1)
                    rec[m]=float(quota[y].mean()/k) if y.any() else ''
                per_event.append(rec)
        for c,y in active.items():
            if not y.any() or y.all():continue
            j=labels.index(c);a=p['semantic']
            wrong=np.delete(a,j,axis=1)
            trace=a[:,j];m=p['motion'];q=p['strength']
            alt=np.mean([auc(y,r)for r in wrong.T])
            rows.append(dict(video=v,fold=folds[v],label=c,n=int(y.sum()),T=t,prevalence=float(y.mean()),
                      cue=auc(y,trace),other=float(alt),specificity=auc(y,trace)-alt,motion=auc(y,m),
                      temporal=auc(y,q),cue_ap=ap(y,trace),motion_ap=ap(y,m),temporal_ap=ap(y,q)))
        allactive=np.any(list(active.values()),axis=0)
        a=pixel_map(v,p['ns'],B);mass=a.sum(1)
        ok=(mass>0)&allactive
        for k in K:
            for m in METHODS:
                mask=z[m,k];quota=mask.sum(1)
                parent={'link':'joint','broken':'joint','joint':'temporal','local':'base'}.get(m,'base')
                dif=(mask&~z[parent,k]).sum(1)
                rec=dict(video=v,fold=folds[v],k=k,method=m,dev=int(v in DEV),T=t,active=int(allactive.sum()),
                  pixel_groups=int(ok.sum()),min=int(quota.min()),max=int(quota.max()),kept=int(quota.sum()),
                  changed=int(dif.sum()),parent=parent,match_edges=int(p['edges']),
                  active_budget=float(quota[allactive].mean()/k) if allactive.any()else '',
                  pixel_coverage=float(np.mean((a*mask).sum(1)[ok]/mass[ok]))if ok.any()else '')
                video.append(rec)
        if v in areas:
            traj.extend(assoc(v,areas[v]))
            for t0,people in areas[v].items():
                for r in people:
                    for (m,k),u in z.items():
                        boxes.append(dict(video=v,t=t0,subject=r['subject'],method=m,k=k,coverage=float(u[t0]@weights(r['boxes']))))
        if i%20==0:print('EVAL',i,flush=True)
    assert len(video)==1600 and len(per_event)==320
    for name,vals in [('temporal_labels',rows),('events',per_event),('video_mask',video),('sparse_boxes',boxes),('correspondence',traj)]:
        table(A/(name+'.csv'),vals)

    for name in ['all','other93',*labels]:
        group=[r for r in rows if name=='all'or(name=='other93' and r['video']not in DEV)or r['label']==name]
        if not group:continue
        dd={f:by_video(group,f)for f in ('cue','other','motion','temporal','specificity','cue_ap','temporal_ap','motion_ap','prevalence')}
        summary=dict(label=name,videos=len(dd['cue']),comparisons=len(group),**{f:average(q.values())for f,q in dd.items()})
        for f,h in [('cue','other'),('cue','motion'),('temporal','motion')]:
            diff,lo,hi=ci(dd[f][v]-dd[h][v]for v in sorted(dd[h]))
            summary[f+'_minus_'+h]=diff;summary[f+'_'+h+'_lo']=lo;summary[f+'_'+h+'_hi']=hi
        sums.append(summary)
    table(A/'label_summary.csv',sums)
    value=[]
    for cohort_name in ('all','other93','dev7'):
        for k in K:
            for m in METHODS:
                def include(r):
                    return r['k']==k and (cohort_name=='all'or (r['video']in DEV)==(cohort_name=='dev7'))
                sel=[v for v in video if include(v) and v['method']==m and v['pixel_coverage']!='']
                ref={v['video']:v['pixel_coverage']for v in video if include(v) and v['method']=='base'}
                mean,lo,hi=ci(q['pixel_coverage']-ref[q['video']]for q in sel)
                b=by_video([v for v in boxes if v['k']==k and v['method']==m],'coverage')
                value.append(dict(scope=cohort_name,k=k,method=m,n=len(sel),
                    pixels=average(r['pixel_coverage']for r in sel),vs_uniform=mean,lo=lo,hi=hi,
                    budget=average(v['active_budget']for v in sel),edited= sum(v['changed'] for v in sel)/sum(v['kept'] for v in sel),
                    boxes_all=average(b.values())if cohort_name=='dev7'else ''))
    table(A/'coverage.csv',value)
    rr=[]
    for subset in ('all','short','long'):
        for k in K:
            q=[r for r in per_event if r['k']==k and (subset=='all'or (subset=='short')==bool(r['short']))]
            h=[r for r in q if r['pairs']]
            if not h:continue
            rec=dict(scope=subset,k=k,unique_events=len(q),sampled=len(h),videos=len(set(r['video']for r in h)))
            for m in ['change','temporal','shift']:
                rec[m]=average(by_video(h,m).values())
                rec[m+'_added']=sum(r[m]>1+1e-6 for r in h)
                rec[m+'_lost']=sum(r[m]<1-1e-6 for r in h)
            rr.append(rec)
    table(A/'allocation.csv',rr)
    totals={k:sum(r[k]for r in traj)for k in ['available','accepted','correct','stationary','shuffled']}
    info=dict(videos=len(folds),unique_events=160,classified=len(rows),rankable_videos=len(set(r['video']for r in rows)),
              pairs=sum(r['T']for r in video if r['k']==101 and r['method']=='base'),traj=totals)
    dump(A/'verified.json',info)
    print('DIAGNOSTICS OK',info)
if __name__=='__main__':main()

