"""Step 4. Keep the original twelve directions fixed. Gradient estimates for 50 new prompts.
Each source gradient belongs to exactly one crop and question. Only the two
non-held-out groups are eligible for an estimate. No answer label enters backprop.
"""
from replace import *
from anchor62 import properties,anchors,calibrate
from functools import lru_cache

E=EX/'4_expand'
@lru_cache(maxsize=3)
def matrix(h,device):
    with np.load(E/f'fold_{h}.npz',allow_pickle=False)as t:
        w=t['W'];u=t['U'];assert w.shape==u.shape==(62,4096)
        assert list(t['ids'])==[q['id']for q in read(D/'concepts62.json')]
        return torch.tensor(w,device=device),torch.tensor((u*w).sum(1),device=device)
def scores(x,h):
    w,b=matrix(h,x.device)
    s=(x.float()@w.T-b).reshape(-1,405,len(w)).cpu().numpy()
    assert np.isfinite(s).all()
    return s
def select62(v,k,example):
    ctx,x,z,sc,norm,ps,nt,meta=example
    assert meta['video']==v
    return indices(scores(x,meta['fold']),norm,v,k,'semantic')
def counts(rows):
    return [len({r['video'] for r in rows if r['y']==y})for y in (1,0,None)]
def signature(r):
    return (r['video'],tuple(r['frames']),tuple(map(tuple,r['boxes'])),tuple(map(tuple,r['cues'])))
def build(e,d,concepts,prop):
    grid=CFG['crop_grid']
    @lru_cache(maxsize=64)
    def encode(sig):
        v,ns,boxes,cues=sig
        im,local,size=crop(get_frames(v,ns),boxes,cues)
        x,z=e.encode(rescale(im,grid),grid)
        return x,z,overlap(local,grid,size=size,mode='any')
    @lru_cache(maxsize=192)
    def gradient(c,sig):
        v,ns,*_=sig
        x,z,mask=encode(sig)
        ctx=e.tokens(concepts[c]['question'],ns,d.meta[v]['fps'],grid)
        return e.gradient(ctx,x,z,mask)
    old=list(d.questions)
    frozen={h:load_vectors(h,old)for h in 'ABC'}
    mats={h:[[],[]]for h in 'ABC'}
    stats=[];details=[];start=time.time()
    for j,(c,info)in enumerate(concepts.items()):
        for h in 'ABC':
            if c in old:
                w,u=[part[old.index(c)] for part in frozen[h]]
                r=read(OUT/'directions'/h/(c+'.json'))
                assert r['question']==info['question']
                rows=r['calibration']
                mode='frozen_pilot'
                allr=d.examples(c)
            else:
                allr=prop[c]
                rows,mode=calibrate(d,c,h,allr)
                grad_by_v=defaultdict(list)
                for r in rows:
                    v=r['video']
                    assert h!=d.group[v]
                    grad,center,logit=gradient(c,signature(r))
                    grad_by_v[v].append(np.stack((grad,center)))
                    details.append(dict(held=h,mode=mode,**r,logit=logit,grad_norm=float(np.linalg.norm(grad))))
                w,u=np.mean([np.mean(z,axis=0) for z in grad_by_v.values()],axis=0)
            assert all(d.group[r['video']]!=h for r in rows)
            assert w.shape==u.shape==(4096,) and np.isfinite(w).all() and np.isfinite(u).all()
            assert np.linalg.norm(w)>1e-9
            mats[h][0].append(w);mats[h][1].append(u)
            val=[r for r in allr if r['fold']==h]
            pos,neg,neutral=counts(rows)
            assert pos==neg
            ep,en,_=counts(val)
            stats.append(dict(concept=c,zh=info['semantic_zh'],fold=h,mode=mode,positive_videos=pos,
              negative_videos=neg,unlabelled_videos=neutral,total_fit_videos=len({r['video']for r in rows}),
              held_positive=ep,held_negative=en,gradient_norm=float(np.linalg.norm(w)),
              held_auc='',norm_auc='',matched_auc='',top20='',norm_top20='',scope='pilot_see_1_norm' if c in old else 'candidate_only'))
        if j%4==1:print('FIT',j+1,c,gradient.cache_info(),round(time.time()-start,1),flush=True)
    gradient.cache_clear();encode.cache_clear()
    dump(E/'calibration.json',details)
    for h in 'ABC':
        w,u=map(np.stack,mats[h])
        for i,c in enumerate(old):
            t=list(concepts).index(c)
            assert np.array_equal(w[t],frozen[h][0][i]) and np.array_equal(u[t],frozen[h][1][i])
        np.savez_compressed(E/f'fold_{h}.npz',W=w,U=u,ids=np.array(list(concepts)))
    table(E/'support.csv',stats)
    return stats

@torch.no_grad()
def assess(e,d,concepts,prop,stats):
    by=defaultdict(list)
    for c,rows in prop.items():
        for r in rows:by[r['video'],r['frames']].append(r)
    seen=[];interventions=[];names=list(concepts)
    for t,((v,ns),examples)in enumerate(sorted(by.items())):
        h=d.group[v]
        x,z=e.encode(rescale(get_frames(v,ns),G),G)
        raw=scores(x,h)[0]
        norm=x.float().norm(dim=1).cpu().numpy()
        matched=[norm_permute(raw,norm,seed('ranknull',v,ns,i))for i in range(5)]
        for r in examples:
            c=r['c'];j=names.index(c)
            w=overlap(r['boxes'],G)
            s=raw[:,j]
            seen.append(dict(concept=c,video=v,fold=h,id=r['id'],kind=r['kind'],y=r['y'],score=pool(s,w),
                              norm=pool(norm,w),coverage=float(w[choose(s,20)].sum()/w.sum()),
                              norm_coverage=float(w[choose(norm,20)].sum()/w.sum()),
                              **{'m'+str(i):pool(u[:,j],w)for i,u in enumerate(matched)}))
        # Separate from single-concept AUROC. Does the selector used with V5
        # preserve the calibration question on the same uncropped pair?
        jobs=sorted({r['c'] for r in examples if r['y']})
        if jobs:
            old=raw[:,[names.index(c) for c in d.questions]]
            kept=[equal_semantics(a,k)for k in K for a in (old,raw)]
            for c in jobs:
                j=names.index(c)
                tok=e.tokens(concepts[c]['question'],ns,d.meta[v]['fps'],G)
                center=x.float().mean(0).to(x.dtype)
                variants=[(x,z,None)]
                for values in [raw[:,j],norm]+[a[:,j]for a in matched]:
                    new=x.clone()
                    new[torch.as_tensor(choose(values,20),device=x.device)]=center
                    variants.append((new,z,None))
                m=batch_margin(e,tok,variants)
                kq=[]
                for i in (0,2):
                    kq.extend(batch_margin(e,tok,[(x,z,flag)for flag in kept[i:i+2]]))
                interventions.append(dict(concept=c,video=v,fold=h,frame=ns[0],full=m[0],
                  drop_raw=m[0]-m[1],drop_norm=m[0]-m[2],drop_matched=m[0]-np.mean(m[3:]),
                  margin12_101=kq[0],margin62_101=kq[1],margin12_202=kq[2],margin62_202=kq[3]))
        if t%30==0:print('PROBE',t+1,len(by),len(interventions),flush=True)
    for a in stats:
        if a['mode']=='frozen_pilot':continue
        rr=[r for r in seen if r['concept']==a['concept']and r['fold']==a['fold']]
        pos=[r for r in rr if r['y']]
        if pos:
            a['top20']=vmean(pos,'coverage');a['norm_top20']=vmean(pos,'norm_coverage')
        if a['held_positive'] and a['held_negative']:
            a['held_auc']=binary(rr,'score')[0]
            a['norm_auc']=binary(rr,'norm')[0]
            a['matched_auc']=np.mean([binary(rr,'m'+str(i))[0]for i in range(5)])
    table(E/'support.csv',stats)
    table(E/'candidate_readout.csv',seen)
    table(E/'candidate_interventions.csv',interventions)
    return dict(full_view_pairs=len(by),candidate_positive_questions=len(interventions))
def run():
    assert read(EX/'3_hybrid'/'checks.json')['runs']==800
    d=Campus();concepts=properties(d);prop=anchors(d)
    dump(E/'windows.json',prop)
    e=Engine()
    stats=build(e,d,concepts,prop)
    assert len(stats)==186
    checks=assess(e,d,concepts,prop,stats)
    dump(E/'matrix.json',dict(shape=[3,62,4096],concepts=concepts,question_type='yes-minus-no',
         counts=dict(collections.Counter(t['mode']for t in stats)),pilot_identical=36,
         zero_observed_positive=[c for c,rr in prop.items() if not counts(rr)[0]],
         holdout_verified=True,seed=CFG['seed'],**checks))
    print('MATRIX DONE',checks,flush=True)
if __name__=='__main__':run()
