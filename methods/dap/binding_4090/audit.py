from pathlib import Path
import sys,os,json,hashlib,csv
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import bind_score as b,whole_score as w
from bind_core import MULTI,regions
from bind_local import tab
from collections import defaultdict,Counter
import numpy as np
local='--local' in sys.argv
base,extra=b.paths(ROOT/'results' if local else None)
dest=b.LOCAL/'gpu' if local else b.STORE
from itertools import combinations
from study_score import paired
a=dest/'analysis'
a.mkdir(exist_ok=True)
def put(name,rows):
    if rows:w.table(a/(name+'.csv'),rows)
def setup():
    refs,rows,old,items=b.gather(base,extra,dest)
    book=w.read(dest/'identity_review.json')
    assert all(not ids or v in book for v,ids in items.items())
    done=w.mark_codes(refs,{v:items[v]for v in book},book)
    assert not set(done)&set(old)
    return refs,rows,old,done
def audit(refs,rows):
    cfg=w.read(dest/'runs.json')
    assert cfg['runs']==len(rows)==221 and cfg['whole_runs']==119 and cfg['windows']==34
    plan={(r['video'],r['name']):(int(r['start']),int(r['end'])) for r in tab(dest/'windows.csv')}
    allmasks={};masks={};cp={};equal=[];records=[];acts=[];cohort=regions()['multi']
    for v in MULTI:
        ref=w.read(base/f'videos/{v}/full.json')
        frames=ref['frame_indices']
        count=len(frames)//2
        ids=list(range(0,max(count-11,0),8))
        if not ids or ids[-1]!=max(0,count-12):ids.append(max(0,count-12))
        assert sorted([r for (vv,_),r in plan.items() if vv==v])==[(i,min(i+12,count))for i in ids]
        assert {t for (vid,_),(lo,hi) in plan.items() if vid==v for t in range(lo,hi)}==set(range(count))
        for k in (101,202):
            idx=np.load(extra/f'3_hybrid/videos/{v}/mix75_{k}_indices.npy',allow_pickle=False)
            orig=np.zeros((count,405),bool);orig.ravel()[idx]=True
            cp[v,k]=orig
    for (v,m,h),r in rows.items():
        k=int(m.rsplit('_',1)[1]);model=m.rsplit('_',1)[0]
        assert r['video']==v and r['v5_hash']==w.V5 and r['policy']==model and r['fold']==refs[v]['fold']
        assert r['grid']==[27,15] and r['n_generated']<=512
        full=rows[v,'full_405','whole']
        assert full['frame_indices']==w.read(base/f'videos/{v}/full.json')['frame_indices']
        t=len(full['frame_indices'])//2
        i,j=(0,t) if h=='whole' else plan[v,h]
        assert r['frame_indices']==full['frame_indices'][i*2:j*2] and r['visual_kept']==(j-i)*k and r['visual_full']==(j-i)*405
        target=dest if h=='whole' else dest/'windows'/h
        idx=np.load(target/f'videos/{v}/{m}_indices.npy',allow_pickle=False)
        assert np.all(np.diff(idx)>0) and 0<=idx[0]<=idx[-1]<405*(j-i)
        z=np.zeros((j-i,405),bool);z.ravel()[idx]=True
        assert (z.sum(axis=1)==k).all()
        allmasks[v,m,h]=z
        if h=='whole':
            masks[v,m]=z
            assert r['prompt_tokens']==full['prompt_tokens']-t*(405-k)
            if model=='replay':assert np.array_equal(z,cp[v,k])
            if model not in ['native','full']:
                outside=sorted(set(range(t))-set(cohort[v]))
                assert np.array_equal(z[outside],cp[v,k][outside])
        else:
            assert np.array_equal(z,masks[v,m][i:j]) and r['source_group_offset']==i
        cats,aa,valid,schema=w.decoded(r)
        assert not valid or r['strict_json']
        records.append(dict(video=v,scope=h,method=m,groups=j-i,k=k,valid=int(valid),schema=int(schema),
            eos=int(r['stop']),kept=len(idx),generated=r['n_generated'],prompt=r['prompt_tokens'],
            hash_indices=hashlib.sha256(idx.tobytes()).hexdigest(),hash_answer=hashlib.sha256(r['answer'].encode()).hexdigest()))
    for v in MULTI:
        for h in sorted(set(h for vid,_,h in rows if vid==v)):
            for k in [101,202]:
                methods=sorted([m for vv,m,hh in rows if v==vv and hh==h and m.endswith(str(k))])
                for p,q in combinations(methods,2):
                    z1=allmasks[v,p,h];z2=allmasks[v,q,h]
                    same=np.array_equal(z1,z2)
                    same_a=rows[v,p,h]['answer']==rows[v,q,h]['answer']
                    equal.append(dict(video=v,scope=h,k=k,first=p,second=q,changed=int((z1&~z2).sum()),same_mask=int(same),same_answer=int(same_a)))
    put('all_checks',records);put('paired_masks',equal)
    info=dict(runs=len(records),whole=119,windows=len(plan),window_runs=102,
        valid=sum(r['valid']for r in records),schema=sum(r['schema']for r in records),eos=sum(r['eos']for r in records),
        same_mask_pairs=sum(r['same_mask'] for r in equal),same_input_conflicts=sum(r['same_mask'] and not r['same_answer'] for r in equal),
        whole_pairs=sum(len(rows[v,'full_405','whole']['frame_indices'])//2 for v in MULTI),
        edited_candidates=sum(len(cohort[v]) for v in MULTI),max_gib=max(r['peak_gib'] for r in rows.values()))
    print('CHECKS',info)
    return info

def evaluate(refs,rows,marks):
    from bind_analyze import window_events
    events=window_events()
    actors=[];times=[];multi=[];zs={};category={}
    for (v,m,h),r in rows.items():
        cats,aa,valid,ok=w.decoded(r)
        if h=='whole':
            zs[v,m],category[v,m]=w.det(v,m,r,refs[v],marks,[])
        else:
            where=r['frame_indices']
            active={(t,k)for t,intervals in events[v].items()for lo,hi,k in intervals if any(lo<=f<=hi for f in where)}
            actual={c for _,c in active}
            n=sum(len(obj['labels'])for obj in aa)
            hits=set()
            for obj in aa:
                tag=marks.get(w.key(v,obj),'-')
                hits.update((tag,k) for k in obj['labels'] if (tag,k)in active)
            times.append(dict(video=v,window=h,method=m,first=where[0],last=where[-1],gt=len(actual),pred=len(set(cats)),tp=len(actual&set(cats)),
                actor_gt=len(active),actor_pred=n,actor_strict=len(hits),labels='|'.join(sorted(actual)),response='|'.join(sorted(set(cats))),
                actor_hits='|'.join(t+'_'+k for t,k in sorted(hits)),valid=int(valid),schema=int(ok),visual_kept=r['visual_kept'],prompt_tokens=r['prompt_tokens']))
        for i,o in enumerate(aa):
            tag=marks.get(w.key(v,o),'-')
            actors.append(dict(video=v,scope=h,method=m,entry=i,review=tag,labels='|'.join(o['labels']),desc=o['desc'],detail=o['detail']))
    methods=sorted({m for v,m,h in rows if h=='whole'})
    for v in MULTI:
        for p,r in refs[v]['actors'].items():
            expected=set(r['labels'])
            if len(expected)<2:continue
            for m in methods:
                for kind in ['whole','window']:
                    found=set();labels=set();contiguous=False;exact=False;aligned=set();seen=False;applicable=False
                    for (u,k,h),val in rows.items():
                        if u!=v or k!=m or (kind=='whole')!=(h=='whole'):continue
                        applicable=True
                        pred,aa,valid,schema=w.decoded(val)
                        labels.update(pred)
                        for o in aa:
                            if marks.get(w.key(v,o))!=p:continue
                            seen=True
                            ys=set(o['labels'])
                            found|=ys
                            contiguous|=expected<=ys
                            exact|=expected==ys
                            for lo,hi,c in events[v][p]:
                                if c in ys and any(lo<=f<=hi for f in val['frame_indices']):aligned.add(c)
                    if applicable:
                        status=('exact' if exact else 'extra_labels' if contiguous else 'split' if expected<=found else
                            'category_missing' if not expected<=labels else 'partial_identity' if seen else 'identity_unresolved')
                        multi.append(dict(video=v,subject=p,kind=kind,method=m,complete_category=int(expected<=labels),
                            strict_union=int(expected<=found),aligned_union=int(expected<=aligned),strict_same_entry=int(contiguous),strict_exact=int(exact),
                            status=status,gt='|'.join(sorted(expected)),strict_labels='|'.join(sorted(found)),aligned='|'.join(sorted(aligned))))
    put('all_actors',actors);put('window_by_clip',times);put('multi_attribution',multi)
    tr=[]
    for m in sorted({r['method'] for r in times}):
        z=[r for r in times if r['method']==m];assert len(z)==34
        def su(k):return sum(r[k]for r in z)
        l=[q for q in multi if q['kind']=='window' and q['method']==m]
        assert len(l)==10
        tr.append(dict(method=m,windows=len(z),valid=su('valid'),gt=su('gt'),pred=su('pred'),tp=su('tp'),
            actor_gt=su('actor_gt'),actor_pred=su('actor_pred'),actor_strict=su('actor_strict'),
            temporal_class_f1=2*su('tp')/(su('gt')+su('pred')),temporal_strict_f1=2*su('actor_strict')/(su('actor_gt')+su('actor_pred')),
            visual_kept=su('visual_kept'),prompt=su('prompt_tokens'),**{k:sum(r[k] for r in l)for k in ['complete_category','strict_union','aligned_union','strict_same_entry','strict_exact']}))
    put('window_temporal',tr)
    sm=[]
    for m in methods:
        s=[q for q in multi if q['kind']=='whole' and q['method']==m];assert len(s)==10
        cnt=Counter(q['status']for q in s)
        sm.append(dict(method=m,**{k:sum(r[k] for r in s)for k in ['complete_category','strict_union','aligned_union','strict_same_entry','strict_exact']},
              **{k:cnt[k]for k in ['split','category_missing','identity_unresolved','partial_identity','extra_labels']}))
    put('multi_summary',sm)
    tests=[]
    for k in ['101','202']:
        for m in ['link_joint','link_pmv','oracle_joint','oracle_pmv','frame','replay','native']:
            tests.append((m+'_'+k,'full_405'))
        for p,q in [('native','replay'),('link_joint','frame'),('link_pmv','frame'),('link_joint','native'),('link_pmv','replay'),('link_joint','shuffle_joint')]:
            tests.append((p+'_'+k,q+'_'+k))
    put('extra_paired',paired(MULTI,zs,tests))
    checks=[]
    from itertools import product
    alltests=sorted(set(tests+[(j['method'],j['reference']) for j in tab(dest/'whole_paired.csv')]))
    for m,ref in alltests:
        def arr(u):
            return np.array([[2*zs[v,u]['actor_strict'],zs[v,u]['actor_gt']+zs[v,u]['actor_pred']] for v in MULTI],float)
        y,z=arr(m),arr(ref)
        def f(r):
            total=r.sum(0);return total[0]/total[1]
        diff=f(y)-f(z)
        null=[]
        for flags in product([False,True],repeat=len(MULTI)):
            ix=np.array(flags)[:,None]
            null.append(f(np.where(ix,y,z))-f(np.where(ix,z,y)))
        leave=[f(np.delete(y,i,0))-f(np.delete(z,i,0)) for i in range(len(MULTI))]
        checks.append(dict(method=m,reference=ref,strict_f1_delta=diff,n=len(MULTI),swaps=len(null),
            p_two_sided=float(np.mean(np.abs(null)>=abs(diff)-1e-12)),omit_min=min(leave),omit_max=max(leave)))
    put('strict_sensitivity',checks)
    return tr
def coverage(rows):
    from bind_core import weights
    from bind_analyze import window_events
    g=regions()['multi'];events=window_events()
    details=[];summary=[]
    for (v,m,h),r in rows.items():
        if h!='whole':continue
        ids=np.load(dest/f'videos/{v}/{m}_indices.npy',allow_pickle=False)
        masks=np.zeros(r['visual_full'],bool);masks[ids]=True;masks=masks.reshape(-1,405)
        for t,people in g[v].items():
            for q in people:
                p=q['subject'];wgt=weights(q['boxes'])
                active=any(min(hi,q['frames'][1])>=max(lo,q['frames'][0])for lo,hi,c in events[v].get(p,[]))
                details.append(dict(video=v,t=t,method=m,subject=p,active=int(active),coverage=float(masks[t]@wgt)))
    for m in sorted(set(q['method']for q in details)):
        for typ in ['active','all']:
            rr=[r for r in details if r['method']==m and (typ=='all'or r['active'])]
            scores=[np.mean([r['coverage']for r in rr if r['video']==v])for v in MULTI if any(r['video']==v for r in rr)]
            summary.append(dict(method=m,box=typ,videos=len(scores),observations=len(rr),mean=np.mean(scores),pooled=np.mean([r['coverage']for r in rr])))
    put('box_details',details);put('box_means',summary)

def relation_report():
    from bind_core import ci,by_video
    details=tab(dest/'binding_interventions.csv')
    orders=tab(dest/'binding_scores.csv')
    out=[];paired_rows=[];cal=[]
    assert len(details)==204 and len(orders)==272
    for fold in 'ABC':
        for r in w.read(dest/f'relation_{fold}.json'):
            assert r['minimum_per_pair']>.999 and r['same_device_cos']>.99
            cal.append(dict(fold=fold,**{k:v for k,v in r.items()if k!='source_videos'}))
    assert len(cal)==9
    put('calibration',cal)
    for c in ['R01','R05','R06']:
        by={}
        for method in ['pmv','ds8','ds16','ds24','deepstack','joint']:
            rs=[q.copy()for q in details if q['concept']==c and q['method']==method]
            for row in rs:
                for k in ['reference','target_drop','control_drop','delta']:row[k]=float(row[k])
                assert np.isclose(row['delta'],row['target_drop']-row['control_drop'])
            d=by_video(rs,'delta')
            by[method]=d
            avg,lo,hi=ci(d.values())
            out.append(dict(concept=c,method=method,n=len(d),comparisons=len(rs),
                target_drop=np.mean(list(by_video(rs,'target_drop').values())),control_drop=np.mean(list(by_video(rs,'control_drop').values())),
                delta=avg,lower=lo,upper=hi,positive=sum(v>0 for v in d.values()),median=np.median(list(d.values()))))
        for method in ['joint','deepstack','ds24']:
            assert by[method].keys()==by['pmv'].keys()
            z=[by[method][k]-by['pmv'][k] for k in sorted(by[method])]
            diff,lo,hi=ci(z)
            paired_rows.append(dict(concept=c,method=method,ref='pmv',diff=diff,lo=lo,hi=hi,n=len(z)))
    put('effects',out);put('effects_paired',paired_rows)
    print('RELATIONS',len(cal),sum(r['legacy_pass'] for r in cal),sum(r['examples']for r in cal))
if __name__=='__main__':
    relation_report()
    if '--relations-only' not in sys.argv:
        refs,rows,old,done=setup()
        marks={**old,**done}
        info=audit(refs,rows)
        b.score(refs,rows,marks,dest)
        evaluate(refs,rows,marks)
        coverage(rows)
        refs_used={w.key(v,item) for (v,_,_),r in rows.items()for item in w.decoded(r)[1] if set(item['labels'])&set(refs[v]['labels'])}
        assert refs_used<=marks.keys()
        info.update(prior_keys=len(refs_used&old.keys()),new_keys=len(done),review_counts=dict(Counter(done.values())))
        w.write(a/'audit.json',info)
        print('OK',info)

