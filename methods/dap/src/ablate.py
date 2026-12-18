"""Follow-up 1. Scene-held-out readouts, norm-conditioned randomization and PMV removal."""
from video import *
from measure import binary,vmean,macro
from collections import defaultdict
EX=ROOT/'outputs'/'next'
A=EX/'1_norm'
G=CFG['primary_grid']
ASK=dict(ALT, O01='Can a person be seen anywhere in this scene?',O03='Is there a skateboard in this view?',
 P02='Is a human torso visible?',P06='Can you see human feet or shoes?',S01='Is anyone standing upright?',
 S02='Is anyone leaning forward?',R05='Can you see a person standing on a skateboard?',R06="Is a person's foot on the deck of a skateboard?")
OTHER=dict(zip(['O01','O02','O03','P02','P05','P06','S01','S02','S07','R01','R05','R06'],
               ['O02','O03','O02','P05','P02','P02','S02','S01','S01','R05','R01','R01']))
def norm_permute(scores,norm,seednum,bins=20):
    """Randomize only within the norm-rank stratum. Null retains all score quantiles within that stratum."""
    rr=np.argsort(norm,kind='stable')
    rng=np.random.default_rng(seednum)
    order=np.arange(len(norm))
    for a in np.array_split(rr,bins):order[a]=rng.permutation(a)
    return scores[order]
def dirs(e,h,cs):
    w,mu=load_vectors(h,cs)
    return (torch.tensor(w,device=e.device),torch.tensor(mu,device=e.device),Projector(h,cs,e.device))
def direct(x,q):
    w,u,p=q
    raw=p(x)
    # Unlike norm(x), subtract the same ROI calibration center as the DaP numerator.
    a=x.float()
    d2=(a*a).sum(-1,keepdim=True)+(u*u).sum(-1)-2*(a@u.T)
    co=raw/(w.norm(dim=1)*d2.clamp_min(1e-8).sqrt())
    norm=a.norm(dim=1)
    return [v.cpu().numpy() for v in (raw,co,norm,p.null(x))]
def batch_margin(e,ctx,variants):
    args=[e.decoder_input(ctx,*args) for args in variants]
    merged={k:torch.cat([z[k] for z in args],dim=1 if k=='position_ids' else 0)
            for k in ('inputs_embeds','position_ids','attention_mask','visual_pos_masks')}
    merged['deepstack_visual_embeds']=[torch.cat([a['deepstack_visual_embeds'][j] for a in args]) for j in range(3)]
    h=e.m.language_model(**merged,use_cache=False).last_hidden_state[:,-1].float()
    f=F.linear(h,e.net.lm_head.weight[e.answers].float())
    return (f[:,0]-f[:,1]).cpu().numpy().astype(float)
def delta_ci(x,k):
    x=np.asarray(x)
    if len(x)==0:return dict(n=0,mean='',lo='',hi='',wins=0)
    r=np.random.default_rng(seed('pairedCI',k))
    boot=r.choice(x,(10000,len(x)),replace=True).mean(1)
    return dict(n=len(x),mean=float(x.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),wins=int((x>0).sum()))
def report_cause(rows):
    out=[];stats=[]
    for c in ASK:
        sub=[t for t in rows if t['concept']==c]
        if not sub:continue
        m=lambda k:np.array([s[k] for s in sub])
        out.append(dict(concept=c,n=len(sub),**{p:float(m(p).mean())for p in ('raw','cos','norm','matched','random','other')}))
        for x,y in [('raw','matched'),('raw','norm'),('raw','other'),('cos','norm'),('raw','cos')]:
            stats.append(dict(concept=c,diff=x+'-'+y,**delta_ci(m(x)-m(y),c)))
    table(A/'cause.csv',out);table(A/'cause_ci.csv',stats)
def modes(mat,c,cs):
    j=cs.index(c)
    raw,co,norm,null,perm=mat
    return dict(raw=raw[:,j],cos=co[:,j],norm=norm,random=null[:,j],other=raw[:,cs.index(OTHER[c])],
                **{f'matched{i}':v[:,j] for i,v in enumerate(perm)})
@torch.no_grad()
def execute():
    A.mkdir(parents=True,exist_ok=True)
    d=Campus();e=Engine();cs=list(d.questions)
    assert set(cs)==set(ASK)
    allmetrics=[];cause=[];link=[];ctrl=[];rawrows=[]
    testdiff=[];oldcorr=[]
    for h in 'ABC':
        q=dirs(e,h,cs)
        mats={}
        ex={c:[r for r in d.examples(c) if r['fold']==h] for c in cs}
        tests=defaultdict(list)
        for c in cs:
            for r in sample_rows(d,c,h,1,6):tests[d.key(r['id'])].append((c,r))
        keys=sorted({d.key(k)for k,r in d.rows.items() if r['fold']==h})
        n=0
        for v,ns in keys:
            x,z=e.encode(rescale(get_frames(v,ns),G),G)
            raw,co,norm,null=direct(x,q)
            # Re-run pair encode for exact alignment of the interventional scores with their source.
            prior=np.load(OUT/'maps'/'27x15'/filename(v,ns))['s']
            oldcorr.append(float(np.corrcoef(raw.ravel(),prior.ravel())[0,1]))
            pp=[norm_permute(raw,norm,seed('ranknull',v,ns,i)) for i in range(5)]
            mat=mats[v,ns]=(raw,co,norm,null,pp)
            for c,r in tests[v,ns]:
                vals=modes(mat,c,cs)
                ctx=e.tokens(ASK[c],ns,d.meta[v]['fps'],G)
                keep={k:choose(s,20)for k,s in vals.items()}
                group=np.empty(405,dtype=int)
                for b,l in enumerate(np.array_split(np.argsort(norm,kind='stable'),20)):group[l]=b
                for i in range(5):
                    assert np.array_equal(np.bincount(group[keep['raw']],minlength=20),np.bincount(group[keep['matched'+str(i)]],minlength=20))
                trials=[(x,z,None)]
                center=x.float().mean(0).to(x.dtype)
                for k,flag in keep.items():
                    masked=x.clone()
                    masked[torch.as_tensor(flag,device=x.device)]=center
                    trials.append((masked,z,None))
                m=batch_margin(e,ctx,trials)
                if len(testdiff)<3:
                    serial=np.array([e.margin(ctx,*t).item()for t in trials[:2]])
                    testdiff.append(float(np.max(abs(serial-m[:2]))))
                    assert testdiff[-1]<.2
                ds={k:float(m[0]-t)for k,t in zip(keep,m[1:])}
                ds['matched']=np.mean([ds['matched'+str(i)] for i in range(5)])
                cause.append(dict(concept=c,fold=h,id=r['id'],video=v,base=m[0],**ds))
                n+=1
            if len(mats)%20==0:print('step1',h,len(mats),len(keys),'QA',n,flush=True)
        table(A/'cause_rows.csv',cause)
        report_cause(cause)
        for c in cs:
            examples=ex[c]
            rows=defaultdict(list)
            for r in examples:
                w=overlap(r['boxes'],G)
                mat=mats[d.key(r['id'])]
                for method,s in modes(mat,c,cs).items():
                    top=choose(s,20)
                    t=dict(concept=c,fold=h,video=r['video'],id=r['id'],kind=r['kind'],y=r['y'],method=method,
                           score=pool(s,w),point=float(w[s.argmax()]>0),coverage=float(w[top].sum()/w.sum()))
                    rows[method].append(t);rawrows.append(t)
            for method,rr in rows.items():
                pos=[x for x in rr if x['y']]
                main=[x for x in rr if x['kind']!='same_object_negative']
                auc,ap,_=binary(main,'score')
                if auc=='' or not pos:continue
                allmetrics.append(dict(concept=c,fold=h,method=method,auc=auc,ap=ap,
                                      point=vmean(pos,'point'),coverage=vmean(pos,'coverage'),
                                      npos=len(pos),nneg=len(main)-len(pos)))
                if c.startswith('R'):
                    hard=[s for s in rr if s['kind']!='easy_no_equipment']
                    if any(s['y']==0 for s in hard):
                        ctrl.append(dict(concept=c,fold=h,method=method,hard_auc=binary(hard,'score')[0],
                                         negative_videos=len({s['video']for s in hard if s['y']==0})))
        for b in d.bind:
            if b['fold']!=h:continue
            for rel in b['pair_labels']:
                p=b['person_id'];ek=b['equipment_source_id'];part='P06'if rel=='R06'else'O01'
                if not all((k,c)in d.screen and d.screen[k,c]['label']=='1'for k,c in [(p,part),(ek,part),(ek,rel)]):continue
                assert d.key(p)==d.key(ek)
                for name,s in modes(mats[d.key(p)],rel,cs).items():
                    val=[pool(s,overlap(d.boxes(k,part),G))for k in (ek,p)]
                    link.append(dict(video=b['video'],id=b['id'],fold=h,concept=rel,method=name,
                                    win=float(val[0]>val[1])+.5*float(val[0]==val[1])))
        print('step1 fold done',h,len(cause),flush=True)
    fields=['auc','ap','point','coverage']
    v=macro(allmetrics,['concept','method'],fields)
    for r in v:
        if r['method'].startswith('matched'):r['method']='matched'
    totals=macro(v,['concept','method'],fields)
    for r in totals:r['replicates']=r.pop('nfolds')
    table(A/'by_fold.csv',allmetrics);table(A/'readout.csv',totals)
    table(A/'overall.csv',macro(totals,['method'],fields))
    table(A/'details.csv',rawrows);table(A/'binding.csv',link);table(A/'hard.csv',ctrl)
    assert len(oldcorr)==303 and len(totals)==72
    dump(A/'check.json',dict(grid=G,readout_pairs=len(oldcorr),testdiff=testdiff,queries=len(cause),
                            previous_projection_median_r=np.median(oldcorr),previous_projection_min_r=min(oldcorr),
                            strata=20,null_repeats=5,causal_topk=20))
    print('STEP1 DONE',len(cause),testdiff)
if __name__=='__main__':execute()
