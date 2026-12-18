"""Post-hoc, selection-only controls. No retuning. The language model still receives all streams."""
from pathlib import Path
import sys,csv,json,time
import numpy as np
from collections import defaultdict
from layers import anchors,connect,episodes,paint,choose,distribute,body_maps,order
from evaluate import R,D,ROOT,O,read,tab,jl,table,pool,auc,mean
def reconstruct(a,f,p):
    b=body_maps(a,f)
    groups=anchors(b,f)
    variants={}
    for variant in ('event','spatial','no_local_DS','no_relative','no_speed'):
        # Hold proposal geometry, DaP scores, PMV background, and feature norms fixed.
        loc=[[dict(z) for z in g]for g in groups]
        if variant=='no_local_DS':
            for g in loc:
                for z in g:
                    z['upper']=z['lower']=np.array([1.],dtype='f')
        tr=connect(loc,p['times'],variant=='spatial')
        if variant in ('no_relative','no_speed'):
            for g in loc:
                for z in g:
                    if variant=='no_relative':z.update(relative=0.,local_delta=0.)
                    else:z.update(speed=0.)
        episodes(tr)
        _,_,event,sig=paint(loc,b,len(groups))
        strength=.75*sig+.25*np.convolve(np.pad(sig,(1,1),mode='edge'),[.2,.6,.2],mode='valid')
        variants[variant]=(event,strength)
    return variants
def main():
    events=tab(D/'binding_events.csv')
    annotations={q['id']:q for q in jl(D/'annotations.jsonl')}
    sample=defaultdict(list)
    for q in tab(D/'screened.csv'):
        info=annotations[q['id']]
        if info['source_action']=='running'and q['concept'] in ('P05','P02') and q['label']=='1':
            sample[q['video']].append((q['concept'],int(q['time_group']),pool([json.loads(q['frame1_xyxy']),json.loads(q['frame2_xyxy'])])))
    rows=[]
    for j,path in enumerate(sorted((R/'plans').glob('*.npz')),1):
        v=path.stem
        with np.load(path)as p,np.load(ROOT/'outputs/temporal_4090/maps'/f'{v}.npz')as a,np.load(R/f'features/{v}.npz')as f:
            p=dict(p);a=dict(a);f=dict(f)
        ns=f['ns'].reshape(-1,2)
        idx=np.stack([order(u) for u in a['base']])
        legacy=[np.unpackbits(p['semantic_'+str(k)],axis=1,count=405,bitorder='little').astype(bool) for k in (101,202)]
        tier=(~legacy[0]).astype(int)+(~legacy[1]).astype(int)
        ix=np.argsort(np.take_along_axis(tier,idx,axis=1),kind='stable');idx=np.take_along_axis(idx,ix,axis=1)
        variants=reconstruct(a,f,p)
        active=np.zeros(len(ns),bool)
        for q in events:
            if q['video']==v and q['label']=='running':active|=((ns>=int(q['start']))&(ns<=int(q['end']))).any(1)
        for name,(priority,strength)in variants.items():
            for k in (101,202):
                mask=choose(idx,priority,distribute(strength,k))
                if name=='event':
                    assert np.array_equal(mask,np.unpackbits(p[f'event_{k}'],axis=1,count=405,bitorder='little')),(v,k)
                cov={c:mean(float(mask[t]@w)for u,t,w in sample[v] if u==c)for c in ('P02','P05')}
                rows.append(dict(video=v,variant=name,budget=k,positive=int(active.any()),within=auc(active,strength),peak=np.mean(np.sort(strength)[-3:]),**cov))
        if j%20==0:print('ABLATE',j,flush=True)
    table(O/'ablation.csv',rows)
    out=[]
    for k in (101,202):
        for name in variants:
            z=[x for x in rows if x['budget']==k and x['variant']==name]
            out.append(dict(budget=k,variant=name,n=len(z),clip=auc([x['positive']for x in z],[x['peak']for x in z]),
                            **{m:mean(x[m]for x in z if x[m]is not None)for m in ('within','P02','P05')}))
    table(O/'ablation_summary.csv',out)
if __name__=='__main__':main()
