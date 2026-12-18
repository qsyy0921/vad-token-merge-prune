"""Evaluate the real tower output, including four synchronized selection masks.
The only role of the frozen DaP vectors here is scoring PMV, never projecting them into DeepStack.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import argparse,csv
from bind_select import *
from bind_local import tab
from functools import lru_cache
VIS=LOCAL/'visual'
K=(101,202)
def read_arr(folder,v,t):
    p=folder/'pmv_cache'/f'{v}_{t:03d}.npy'
    ar=np.load(p).astype(np.float32)
    assert ar.shape==(4,405,4096) and np.isfinite(ar).all()
    return ar
@lru_cache(None)
def params(fold):
    with np.load(ROOT/f'results/weights/fold_{fold}.npz')as src:
        return src['W'],src['b'],list(src['concepts'])
def projected(x,fold):
    W,b,_=params(fold)
    return (x@W.T)-b
def active(times,p,t):
    fs=[a for a in times.get(p,[]) if min(t[1],a[1])>=max(t[0],a[0])]
    return set(a[2]for a in fs)
def log_acc(records):
    for k in ('top1','one_to_one'):
        t=by_video(records,k)
        yield float(np.mean(list(t.values()))) if t else ''
def prior(v,k,method='mix75'):
    dest=ROOT/'results'
    sub=dest/('next/3_hybrid'if method=='mix75'else'whole')
    ix=np.load(sub/'videos'/v/f'{method}_{k}_indices.npy')
    a=np.zeros((len(ix)//k)*405,dtype=bool);a[ix]=True
    assert np.all(a.reshape(-1,405).sum(1)==k)
    return a.reshape(-1,405)
def window_events():
    result=defaultdict(lambda:defaultdict(list))
    for row in tab(D/'binding_events.csv'):
        result[row['video']][row['subject']].append((int(row['start']),int(row['end']),row['label']))
    return result
def descriptor_masked(x,w,mask):
    # x is always unmodified in the decoder. This is an independent re-identification metric.
    # Remove the mean of retained points only, so a discarded point cannot contribute to retrieval.
    idx=np.flatnonzero(mask)
    xx=x[:,idx]
    norms=normalized(xx-xx.mean(1,keepdims=True))
    return normalized(w[:,idx]@norms)
def masked_queries(v,ts,feats,method,k):
    flags={r['id']:bool(np.linalg.norm(feats[r['id']][:,0])>1e-6) for t,rs in ts.items()for r in rs}
    for q in retrieval('multi',v,ts,feats,{'pmv':[0],'joint':[0,1,2,3]}):
        if q['method']=='position':continue
        # An unavailable source or target is always a miss. No ties resolved using IDs.
        rr=[next(r for r in ts[t]if r['subject']==q['subject']) for t in (q['from_t'],q['to_t'])]
        missing=any(not flags[r['id']]for r in rr)
        if missing:q['top1']=q['one_to_one']=q['auc']=0.
        yield dict(**q,policy=method,k=k,missing=int(missing))
def association_summary(obs):
    stats=[]
    for q in sorted(set((r['k'],r['policy'],r['method'])for r in obs)):
        k,p,m=q
        rr=[r for r in obs if (r['k'],r['policy'],r['method'])==q]
        ref=[r for r in obs if r['policy']=='mix75'and r['k']==k and r['method']==m]
        s,b=by_video(rr,'top1'),by_video(ref,'top1')
        delta,lo,hi=ci(s[v]-b[v] for v in sorted(s))
        top,pair=log_acc(rr)
        stats.append(dict(k=k,policy=p,readout=m,videos=len(s),queries=len(rr),
            missing=sum(t['missing']for t in rr),top1=top,one_to_one=pair,vs_mix=delta,lo=lo,hi=hi))
    return stats
def tracking(v,ts,feats):
    measures=[]
    for name,ix in MODES.items():
        bank={};rows=[]
        for t,rr in sorted(ts.items()):
            local=[feats[r['id']]for r in rr]
            keys=address(rr,local,t,bank,'link',ix)
            for i,h in enumerate(keys):
                f=local[i]
                if h in bank:f=normalized(.5*bank[h]['feat']+.5*f)
                bank[h]=dict(feat=f,time=t)
                rows.append((t,rr[i]['subject'],h))
        pairs=[(j==m,k==n)for (i,j,k),(l,m,n)in itertools.combinations(rows,2)if i!=l]
        correct=sum(a and b for a,b in pairs);total=sum(a for a,b in pairs);pred=sum(b for a,b in pairs)
        switches=links=0
        for subj in set(q[1]for q in rows):
            choices=[k for _,s,k in rows if s==subj]
            switches+=sum(i!=j for i,j in zip(choices,choices[1:]));links+=max(0,len(choices)-1)
        measures.append(dict(video=v,method=name,true_pairs=total,predicted_pairs=pred,tp=correct,
            pair_f1=2*correct/max(1,total+pred),links=links,switches=switches,tracks=len(bank)))
    return measures
def record_retrieval(panel,v,ts,features,act):
    data=retrieval(panel,v,ts,features,MODES)
    for row in data:
        def state(t):
            p=row['subject']
            b=next(r for r in ts[t] if r['subject']==p)
            return active(act,p,b['frames'])
        u=state(row['from_t']);w=state(row['to_t'])
        row.update(actor=int(row['subject'].startswith('P')),between_actions=int(bool(u and w and u.isdisjoint(w))),
                   from_actions='|'.join(sorted(u)),to_actions='|'.join(sorted(w)))
    return data
def summarize_identity(rows):
    summary=aggregate_id(rows,VIS)
    out=[]
    for group,func in [('all',lambda r:True),('actors',lambda r:r['actor']==1),
        ('change',lambda r:r['between_actions']==1),('separated',lambda r:r['dt']>=3)]:
        for name in ['position',*MODES]:
            cur=[r for r in rows if r['panel']=='multi'and func(r)and r['method']==name]
            ref=[r for r in rows if r['panel']=='multi'and func(r)and r['method']=='pmv']
            if not cur:continue
            a,b=by_video(cur,'top1'),by_video(ref,'top1')
            delta,lo,hi=ci(a[v]-b[v]for v in sorted(b))
            top,pair=log_acc(cur)
            out.append(dict(scope=group,method=name,videos=len(a),queries=len(cur),top1=top,
                  one_to_one=pair,vs_pmv=delta,lo=lo,hi=hi))
    table(VIS/'identity_slices.csv',out)
    return summary
def panels(folder,main=True):
    data=regions();events=window_events();ref=read(ROOT/'results/whole/reference.json')
    rows=[];assignments=[];coverage=[];calls=[];obs=[];edits=[]
    for panel,g in data.items():
        if panel=='main'and not main:continue
        for v,ts in sorted(g.items()):
            if sum(len(rs)>=2 for rs in ts.values())<2:continue
            feat={}
            def source(t):
                a=read_arr(folder,v,t)
                s=projected(a[0],ref[v]['fold'])
                return a,s,np.linalg.norm(a[0],axis=-1)
            for t,rr in ts.items():
                if len(rr)<2 and panel=='main':continue
                arr=source(t)[0]
                for r in rr:feat[r['id']]=descriptor(arr,r['boxes'])
            rows.extend(record_retrieval(panel,v,ts,feat,events[v]))
            if panel!='multi':continue
            assignments.extend(tracking(v,ts,feat))
            old={k:prior(v,k)for k in K}
            plans,entries=template_run(v,ts,source,old)
            calls.extend(entries)
            for k in K:
                plans['mix75',k]=old[k]
                for other in ['semantic','norm','uniform']:plans[other,k]=prior(v,k,other)
            per_plan=defaultdict(dict)
            for t,rr in ts.items():
                arr=source(t)[0]
                B=[bands(r['boxes'])for r in rr]
                for (m,k),matrix in plans.items():
                    mask=matrix[t]
                    pooled=descriptor_masked(arr,np.concatenate(B),mask)
                    for i,r in enumerate(rr):
                        per_plan[m,k][r['id']]=pooled[:,i*3:i*3+3]
                        a,b,c=B[i]@mask
                        coverage.append(dict(video=v,t=t,subject=r['subject'],k=k,method=m,coverage=a,upper=b,lower=c,
                            active='|'.join(sorted(active(events[v],r['subject'],r['frames'])))))
            path=VIS/'indices';path.mkdir(exist_ok=True,parents=True)
            for (m,k),matrix in plans.items():
                if m in RULES:
                    assert all(np.array_equal(u,w)for t,(u,w) in enumerate(zip(matrix,old[k]))if t not in ts)
                    np.save(path/f'{v}_{m}_{k}.npy',np.flatnonzero(matrix).astype('int32'))
                    for refname in ['mix75','frame','oracle_joint']:
                        diff=(matrix&~plans[refname,k]).sum(1)
                        edits.append(dict(video=v,method=m,reference=refname,k=k,changed=int(diff.sum()),
                          changed_groups=int((diff>0).sum()),pairs=len(ts),total=len(matrix)))
                obs.extend(masked_queries(v,ts,per_plan[m,k],m,k))
            print('SELECTION',v,len(ts),flush=True)
    table(VIS/'mask_changes.csv',edits)
    table(VIS/'association.csv',assignments)
    table(VIS/'box_coverage.csv',coverage)
    table(VIS/'selections.csv',calls)
    table(VIS/'masked_retrieval.csv',obs)
    table(VIS/'masked_summary.csv',association_summary(obs))
    ss=summarize_identity(rows)
    stats=[]
    for m in MODES:
        a=[r for r in assignments if r['method']==m]
        stats.append(dict(method=m,macro_pair_f1=np.mean([r['pair_f1']for r in a]),switches=sum(r['switches']for r in a),
            links=sum(r['links']for r in a),predicted=sum(r['predicted_pairs']for r in a),tp=sum(r['tp']for r in a),gt=sum(r['true_pairs']for r in a)))
    table(VIS/'association_summary.csv',stats)
    print('IDENTITY',len(rows),'TRACK',len(assignments),'MASKED',len(obs),flush=True)
    assert len(rows)==(276 if main else 252)*7 and len(obs)==252*2*10*2

def role_tests(folder):
    # Reapply existing held-out PMV probes to the matched operator vs non-operator task.
    # No projection of PMV weights into a DeepStack layer.
    allr={r['id']:r for r in jl(D/'annotations.jsonl')}
    ok={(q['id'],q['concept']):int(q['label'])for q in tab(D/'screened.csv')}
    gpu={(q['id'],q['concept']):float(q['win'])for q in tab(ROOT/'results/next/1_norm/binding.csv')if q['method']=='raw'}
    obs=[];agreement=[]
    for b in jl(D/'binding_negatives.jsonl'):
        v,t,h=b['video'],b['time_group'],b['fold']
        x=read_arr(folder,v,t)[0]
        s=projected(x,h)
        for c in b['pair_labels']:
            part='P06' if c=='R06'else'O01'
            p=b['person_id'];u=b['equipment_source_id']
            if not all(ok.get((a,i))==1 for a,i in [(p,part),(u,part),(u,c)]):continue
            val=s[:,params(h)[2].index(c)]
            def wgt(a):
                r=allr[a];assert v==r['video']and t==r['time_group']
                return weights([q['boxes_xyxy'][part]for q in r['frames']])
            w,z=wgt(u),wgt(p)
            for k in [405,*K]:
                for m in ['full'] if k==405 else ['mix75','semantic','norm','uniform']:
                    take=np.ones(405,bool)if k==405 else prior(v,k,m)[t]
                    a,y=w*take,z*take
                    missing=a.sum()==0 or y.sum()==0
                    diff=float(val@a/a.sum()-val@y/y.sum())if not missing else None
                    win=0 if missing else float(diff>0)+.5*float(diff==0)
                    if k==405:agreement.append(int(gpu[b['id'],c]==win))
                    obs.append(dict(id=b['id'],concept=c,video=v,t=t,k=k,method=m,operator=u,control=p,
                           hit=win,missing=int(missing),delta=diff,operator_retention=a.sum(),control_retention=y.sum()))
    table(VIS/'relation_cases.csv',obs)
    stats=[]
    for c,k,m in sorted({(q['concept'],q['k'],q['method'])for q in obs}):
        a=[q for q in obs if q['concept']==c and q['k']==k and q['method']==m]
        wins=by_video(a,'hit');val,lo,hi=ci(wins.values())
        stats.append(dict(concept=c,k=k,method=m,comparisons=len(a),videos=len(wins),missing=sum(q['missing']for q in a),
                   hit=val,lo=lo,hi=hi))
    table(VIS/'relation_summary.csv',stats)
    assert len(agreement)==len(gpu)
    dump(VIS/'role_check.json',dict(gpu_comparisons=len(gpu),agreements=sum(agreement)))
def final_check(folder):
    checks=tab(VIS/'gpu_projection_check.csv')
    assert len(checks)==6 and min(float(q['macro_r'])for q in checks)>.92
    enc=tab(VIS/'encoding.csv')
    assert len(enc)>=94
    for q in enc:
        a=read_arr(folder,q['video'],int(q['t']))
        assert a.shape==(4,405,4096)
    sel=tab(VIS/'selections.csv')
    assert len(sel)==47*6*2
    n=0
    for v,ts in regions()['multi'].items():
        for k in K:
            orig=prior(v,k)
            for rule in RULES:
                ids=np.load(VIS/'indices'/f'{v}_{rule}_{k}.npy')
                assert len(ids)==len(orig)*k and ids[0]>=0 and ids[-1]<orig.size and np.all(np.diff(ids)>0)
                mm=np.zeros_like(orig);mm.ravel()[ids]=True
                assert np.all(mm.sum(1)==k)
                assert all(np.array_equal(mm[t],orig[t])for t in range(len(mm))if t not in ts)
                n+=1
    dump(VIS/'verification.json',dict(visual_pairs=len(enc),indices_verified=n,methods=RULES,
         main_queries=24,multi_queries=252,budgets=K,streams=LAYER_NAMES,
         mean_spatial_r=np.mean([float(q['macro_r'])for q in checks]),
         top20=np.mean([float(q['top20_overlap'])for q in checks]),**read(VIS/'role_check.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['all','multi','identity','relations'],default='all')
    args=p.parse_args();VIS.mkdir(parents=True,exist_ok=True)
    if args.stage!='relations':panels(args.root,main=args.stage!='multi')
    if args.stage in ['all','relations']:role_tests(args.root);final_check(args.root)
    print('VISUAL AUDIT DONE',args.stage)
