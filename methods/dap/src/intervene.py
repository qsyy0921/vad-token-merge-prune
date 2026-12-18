"""Interventions on held-out, uncropped frame pairs. No spatial label enters selection."""
from project import *
from measure import binary, vmean
ALT={
    'O02':'Can a bicycle be seen anywhere in this scene?',
    'P05':'Are any human legs visible in this scene?',
    'S07':'Is anyone taking a long stride, with one leg far in front of the other?',
    'R01':'Is anyone sitting astride a bicycle in this scene?'}
DISTRACTOR={'O02':'S07','P05':'O02','S07':'R01','R01':'P05'}
RATES=(.75,.50,.25,.10,.05)

def choose(values,k):
    if k==len(values):return np.ones(k,dtype=bool)
    assert 0<k<len(values)
    use=np.zeros(len(values),dtype=bool)
    use[np.argsort(-values,kind='stable')[:k]]=True
    return use
def uniform(n,k):
    # Even coverage in two dimensions on the row-major grid using systematic ordering.
    a=np.zeros(n,dtype=bool)
    a[np.floor((np.arange(k)+.5)*n/k).astype(int)]=True
    return a
def sample_rows(d,c,h,y,cap):
    cand=[r for r in d.examples(c) if r['fold']==h and r['y']==y and r['kind']!='same_object_negative']
    grouped=collections.defaultdict(list)
    for r in cand:grouped[r['video']].append(r)
    return [min(grouped[v],key=lambda r:seed('trial-pair',c,r['id'])) for v in sorted(grouped,key=lambda v:seed('trial-video',v,c))[:cap]]
@torch.no_grad()
def test(e,d,h,cap):
    path=OUT/'intervention'/h
    path.mkdir(exist_ok=True,parents=True)
    g=CFG['primary_grid'];cs=list(d.questions)
    p=Projector(h,cs,e.device)
    cause=[];suff=[];paired=[]
    for c in CFG['pilot']:
        selected=sample_rows(d,c,h,1,cap)
        controls=sample_rows(d,c,h,0,cap)
        assert all(r['fold']==h for r in selected+controls)
        for r in selected+controls:
            k,v,ns=r['id'],r['video'],r['frames']
            fps=d.meta[v]['fps']
            ims=get_frames(v,ns)
            # Diagnostic only. This QA question sees a crop. PMV maps above use the full field.
            crop_ims,local,sz=crop(ims,r['boxes'],r['cues'])
            cg=CFG['crop_grid']
            cx,cz=e.encode(rescale(crop_ims,cg),cg)
            ctx=e.tokens(d.questions[c],ns,fps,cg)
            qa=e.margin(ctx,cx,cz).item()
            w=overlap(local,cg,size=sz)
            crop_score=pool(p(cx)[:,cs.index(c)].cpu().numpy(),w)
            x,z=e.encode(rescale(ims,g),g)
            sc=p(x).cpu().numpy()
            target=sc[:,cs.index(c)]
            score=pool(target,overlap(r['boxes'],g))
            paired.append(dict(fold=h,concept=c,id=k,video=v,y=r['y'],negative=r['kind'],model=qa,crop=crop_score,scene=score))
            if not r['y']:continue
            # Distinct neutral wording for causal/sufficiency responses.
            input_=e.tokens(ALT[c],ns,fps,g)
            def margin(t=x,keep=None):return e.margin(input_,t,z,keep).item()
            ref=margin()
            assert abs(ref-margin(keep=np.ones(len(x),bool)))<.0001
            norm=x.float().norm(dim=-1).cpu().numpy()
            rng=np.random.default_rng(seed('controls',v,c,k))
            ranks={'semantic':target,'low':-target,'other':sc[:,cs.index(DISTRACTOR[c])],'norm':norm,
                   **{'random'+str(i):rng.random(len(x)) for i in range(3)}}
            n=max(1,round(.05*len(x)))
            center=x.float().mean(0).to(x.dtype)
            for policy,values in ranks.items():
                selected_mask=choose(values,n)
                t=x.clone()
                t[torch.as_tensor(selected_mask,device=t.device)]=center
                after=margin(t)
                cause.append(dict(fold=h,concept=c,id=k,video=v,policy=policy,n=n,base=ref,changed=after,drop=ref-after))
            for rate in RATES:
                count=max(1,round(rate*len(x)))
                for policy in ['semantic','norm','uniform','random0']:
                    flag=uniform(len(x),count) if policy=='uniform' else choose(ranks[policy],count)
                    assert flag.sum()==count
                    m=margin(keep=flag)
                    suff.append(dict(fold=h,concept=c,id=k,video=v,policy=policy,ratio=rate,n=count,total=len(x),
                                     base=ref,changed=m,drop=ref-m,abs_error=abs(ref-m),same=int((ref>=0)==(m>=0)),yes=int(m>=0)))
        for name,rs in [('cause',cause),('sufficiency',suff),('paired',paired)]:table(path/(name+'.csv'),rs)
        print('INTERVENE',h,c,len(selected),'positive',len(controls),'negative',flush=True)
    result=[]
    for c in CFG['pilot']:
        ps=[r for r in paired if r['concept']==c]
        cs1=[r for r in cause if r['concept']==c]
        ids=sorted({r['id']for r in cs1})
        deltas=[]
        for k in ids:
            row={r['policy']:r['drop']for r in cs1 if r['id']==k}
            deltas.append(row['semantic']-np.mean([row['random'+str(i)]for i in range(3)]))
        def m(a):
            return float(np.mean([r['drop']for r in cs1 if r['policy'].startswith(a)]))
        result.append(dict(fold=h,concept=c,n=len(ids),qa_auc=binary(ps,'model')[0],crop_auc=binary(ps,'crop')[0],
                           full_fov_auc=binary(ps,'scene')[0],semantic_drop=m('semantic'),random_drop=m('random'),other_drop=m('other'),
                           low_drop=m('low'),norm_drop=m('norm'),paired_diff=np.mean(deltas),wins=int(sum(x>0 for x in deltas))))
    table(path/'summary.csv',result)
    comp=[]
    for rate in RATES:
        for policy in ['semantic','norm','uniform','random0']:
            ss=[r for r in suff if r['ratio']==rate and r['policy']==policy]
            comp.append(dict(ratio=rate,policy=policy,n=len(ss),**{k:np.mean([r[k]for r in ss])for k in ['drop','abs_error','same','yes']}))
    table(path/'budgets.csv',comp)
    print('INTERVENTION COMPLETE',h)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',default='B')
    parser.add_argument('--cap',type=int,default=6)
    args=parser.parse_args()
    d=Campus();e=Engine()
    for h in args.folds:test(e,d,h,args.cap)
