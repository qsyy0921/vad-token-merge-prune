"""Same blind identity rubric and hash-locked records as the previous run."""
from review import *
import itertools
from policy import budgets
from bind_core import ci
from supplement import MORE
EXTRA='--extra' in sys.argv
M=METHODS+(MORE if EXTRA else [])
A=D/('combined'if EXTRA else 'primary')
def plans(v):
    with np.load(D/'plans'/f'{v}.npz') as p:
        z={name+'_'+str(k):np.unpackbits(p[name+'_'+str(k)],axis=1,count=405,bitorder='little').astype(bool)for name in METHODS for k in K}
        if EXTRA:
            with np.load(D/'supplement/plans'/f'{v}.npz')as b:
                assert np.array_equal(b['ns'],p['ns'])
                for k in K:
                    for name in MORE:z[name+'_'+str(k)]=np.unpackbits(b[name+'_'+str(k)],axis=1,count=405,bitorder='little').astype(bool)
                    for name in ['base','joint']:assert np.array_equal(p[name+'_'+str(k)],b[name+'_'+str(k)])
        return z,p['ns'].tolist(),p['strength'],p['motion'],p['semantic']
def load():
    book=w.read(bookpath)
    packets={v:new(v) for v in V}
    assert all(v in book or not packets[v]for v in V)
    fresh=w.mark_codes(refs,packets,book)
    if EXTRA:
        more=w.read(D/'supplement'/'identity_review.json')
        keys={v:new(v,True)for v in V}
        assert all(v in more or not keys[v]for v in V)
        latter=w.mark_codes(refs,keys,more)
        assert not set(latter)&set(fresh)
        fresh.update(latter)
    assert not set(prev)&set(fresh)
    return {**prev,**fresh},fresh
def solve():
    marks,fresh=load()
    rows={};zs={};cl={};raw=[];rep=[];summary=[];pc=[];stable=[];audit=[];used=set()
    ms=[f'{m}_{k}'for k in K for m in M]
    matches=[]
    for v in V:
        z,ns,signal,motion,ac=plans(v)
        for k in K:
            q=budgets(signal,k)
            old=w.read(prior/f'videos/{v}/native_{k}.json')
            assert old['frame_indices']==ns
            for m in M:
                key=m+'_'+str(k)
                n=z[key].sum(1)
                expect={'base':np.full(len(n),k),'local':np.full(len(n),k),'change':budgets(motion,k),'shift':np.roll(q,len(q)//2)}.get(m,q)
                if m in ['motionloc','semloc','spatialshift']:expect=np.full(len(n),k)
                if m=='motionboth':expect=budgets(motion,k)
                assert np.array_equal(n,expect)
                pp=(D/'supplement' if m in MORE else D)/f'videos/{v}/{key}.json'
                r=w.read(pp);rows[v,key]=r
                assert r['policy']==m and r['video']==v and r['fold']==refs[v]['fold'] and r['frame_indices']==ns and r['grid']==[27,15]
                assert r['v5_hash']==w.V5 and r['visual_full']==len(ns)//2*405 and r['visual_kept']==k*len(n)
                assert r['prompt_tokens']==old['prompt_tokens']
                ids=np.load(pp.with_name(pp.stem+'_indices.npy'))
                assert np.array_equal(ids,np.flatnonzero(z[key])) and len(ids)==len(n)*k
                if m=='base':
                    assert np.array_equal(ids,np.load(prior/f'videos/{v}/native_{k}_indices.npy'))
                    stable.append(int(old['answer']==r['answer']))
                cats,aa,valid,ok=w.decoded(r)
                for o in aa:
                    if set(o['labels'])&set(refs[v]['labels']):used.add(w.key(v,o))
                zs[v,key],cl[v,key]=w.det(v,key,r,refs[v],marks,raw)
                audit.append(dict(video=v,method=key,k=k,groups=len(n),min=n.min(),max=n.max(),kept=len(ids),
                       prompt=r['prompt_tokens'],original=r['visual_full'],valid=int(valid),schema=int(ok),stop=int(r['stop']),
                       allocated_gib=r['peak_gib'],index_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),answer_sha256=hashlib.sha256(r['answer'].encode()).hexdigest()))
                for sid,item in refs[v]['actors'].items():
                    truth=set(item['labels'])
                    if len(truth)<2:continue
                    predicted=[set(o['labels'])for o in aa if marks.get(w.key(v,o))==sid]
                    joined=set().union(*predicted)
                    status='exact' if truth in predicted else 'extra' if any(truth<=g for g in predicted)else 'split' if truth<=joined else 'category_missing' if not truth<=set(cats) else 'partial' if predicted else 'unresolved'
                    rep.append(dict(video=v,subject=sid,method=key,status=status,truth='|'.join(sorted(truth)),union='|'.join(sorted(joined)),
                             missing='|'.join(sorted(truth-set(cats))),all_labels=int(truth<=set(cats)),union_correct=int(truth<=joined),exact=int(truth in predicted)))
            for first,second in itertools.combinations(M,2):
                a=first+'_'+str(k);b=second+'_'+str(k);diff=(z[a]&~z[b]).sum(1)
                matches.append(dict(video=v,k=k,a=first,b=second,replaced=diff.sum(),slots=z[a].sum(),groups=int((diff>0).sum()),equal=int(rows[v,a]['answer']==rows[v,b]['answer'])))
    assert len(rows)==len(M)*14 and used<=marks.keys()
    old=w.METHODS
    try:
        w.METHODS=ms
        w.aggregate('multi_7',V,zs,cl,summary,pc)
    finally:w.METHODS=old
    for row in summary:
        rr=[r for r in rep if r['method']==row['method']]
        assert len(rr)==10 and sum(r['exact']for r in rr)==row['whole_multi']
        for key in ('all_labels','union_correct'):row[key]=sum(r[key]for r in rr)
        count=Counter(r['status']for r in rr)
        for f in ['category_missing','partial','unresolved','extra','split']:row[f]=count[f]
    A.mkdir(exist_ok=True)
    tests=[('change','base'),('temporal','base'),('temporal','shift'),('temporal','change'),('local','base'),
           ('joint','base'),('joint','temporal'),('joint','local'),('link','base'),('link','joint'),('link','broken')]
    if EXTRA:
        tests.extend([('semloc','motionloc'),('local','motionloc'),('motionloc','base'),('local','spatialshift'),
                ('motionboth','base'),('joint','motionboth'),('joint','motmatched'),('semmatched','motmatched')])
    pairs=[(x+'_'+str(k),y+'_'+str(k)) for k in K for x,y in tests]
    pp=paired(V,zs,pairs)
    for q in pp:
        if q['metric']!='strict_f1':continue
        def counts(m):
            return np.array([(2*zs[v,m]['actor_strict'],zs[v,m]['actor_pred']+zs[v,m]['actor_gt'])for v in V],float)
        def f(a):
            h,n=a.sum(0);return h/n
        x,y=counts(q['method']),counts(q['reference'])
        dif=[]
        for bits in itertools.product([0,1],repeat=7):
            sel=np.asarray(bits,bool)[:,None]
            dif.append(f(np.where(sel,x,y))-f(np.where(sel,y,x)))
        leave=[f(np.delete(x,i,axis=0))-f(np.delete(y,i,axis=0)) for i in range(7)]
        q.update(p_two_sided=float(np.mean(np.abs(dif)>=abs(q['delta'])-1e-12)),omit_min=min(leave),omit_max=max(leave))
    for q in pp:
        for field in ('p_two_sided','omit_min','omit_max'):q.setdefault(field,'')
    for k,v in dict(summary=summary,per_class=pc,video=list(zs.values()),actors=raw,attribution=rep,paired=pp,checks=audit,masks=matches).items():
        w.table(A/(k+'.csv'),v)
    common=[]; note=[]
    for k in K:
        clean=[v for v in V if all(zs[v,m+'_'+str(k)]['valid']for m in M)]
        for m in M:
            h=m+'_'+str(k)
            sel=[zs[v,h] for v in clean];met=w.metrics(sel)
            common.append(dict(method=h,n=len(clean),excluded='|'.join(sorted(set(V)-set(clean))),
                         strict_f1=met['strict_f1'],category_f1=met['category_f1'],complete=sum(t['whole_multi']for t in sel),
                         multi_n=sum(t['multi_actors'] for t in sel)))
            for v in V:
                r=rows[v,h]
                cats,aa,valid,ok=w.decoded(r)
                for actor in aa:
                    if 'running' in refs[v]['labels'] and 'running' not in cats and '跑' in actor['detail']:
                        note.append(dict(video=v,method=h,description=actor['desc'],labels='|'.join(actor['labels']),detail=actor['detail']))
    w.table(A/'complete_cases.csv',common)
    w.table(A/'running_mentions.csv',note)
    repeats=[]
    if EXTRA:
        for v in V:
            for k in K:
                for m in ['base','joint']:
                    p=D/'supplement'/f'videos/{v}/{m}_{k}.json'
                    old=rows[v,m+'_'+str(k)]
                    r=w.read(p)
                    assert r['v5_hash']==w.V5 and r['frame_indices']==old['frame_indices'] and r['prompt_tokens']==old['prompt_tokens']
                    assert np.array_equal(np.load(p.with_name(p.stem+'_indices.npy')),np.flatnonzero(plans(v)[0][m+'_'+str(k)]))
                    repeats.append(dict(video=v,method=m,budget=k,same=int(old['answer']==r['answer']),valid=int(w.decoded(r)[2]),
                         schema=int(w.decoded(r)[3]),stop=int(r['stop'])))
        w.table(A/'repeat.csv',repeats)
    info=dict(different_conditions=len(rows),repeat=len(repeats),generated=len(rows)+len(repeats),base_parity=sum(stable),
              repeat_parity=sum(q['same'] for q in repeats),schema=sum(r['schema'] for r in audit+repeats),
              valid=sum(r['valid']for r in audit+repeats),normal_stop=sum(r['stop']for r in audit+repeats),
              known=len(used&prev.keys()),new=len(fresh),reviews=dict(Counter(fresh.values())),peak_gib=max(r['allocated_gib']for r in audit))
    w.write(A/'verified.json',info)
    print(info)
if __name__=='__main__':solve()

