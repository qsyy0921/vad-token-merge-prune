"""Supplemental checks. Always compute a ratio of totals, including in scene resamples."""
from study_score import *
import csv

def tab(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def scene_check(folder,methods):
    data=tab(folder/'per_video.csv')
    rows={(r['video'],r['method']):r for r in data}
    cams=sorted({v.split('_')[0]for v,m in rows})
    vs=sorted({v for v,m in rows})
    assert len(vs)==100
    rng=np.random.default_rng(61127)
    # One replicate uses exactly the same source scenes in every condition.
    membership=np.array([[int(v.split('_')[0]==s)for v in vs]for s in cams])
    ns=len(cams)
    counts=rng.multinomial(ns,np.ones(ns)/ns,10000)
    assert np.all(membership.sum(axis=0)==1)
    boot=counts@membership
    drop=1-membership
    outputs=[];errors=[]
    for name,hit,true,pred in [('strict_f1','actor_strict','actor_gt','actor_pred'),
         ('category_f1','tp','gt','pred'),('whole_actor_f1','whole_actors','actors','predicted_entries')]:
        def arr(k):return np.asarray([[int(rows[v,m][k])for m in methods] for v in vs])
        num=arr(hit)*2;den=arr(true)+arr(pred)
        vals=num.sum(0)/den.sum(0)
        bootvals=(boot@num)/(boot@den)
        without=(drop@num)/(drop@den)
        for i,m in enumerate(methods):
            if m=='full':continue
            k=m.split('_')[1]
            for j,ref in enumerate(methods):
                if not (ref=='full'or(ref.endswith('_'+k)and ref!=m)):continue
                lo,hi=np.quantile(bootvals[:,i]-bootvals[:,j],[.025,.975])
                hold=without[:,i]-without[:,j]
                outputs.append(dict(method=m,reference=ref,metric=name,scenes=ns,delta=vals[i]-vals[j],
                    low=lo,high=hi,omit_min=float(hold.min()),omit_max=float(hold.max()),
                    omit_min_scene=cams[int(hold.argmin())],omit_max_scene=cams[int(hold.argmax())]))
    table(folder/'scene_paired.csv',outputs)
    for m in methods:
        a=[r for r in data if r['method']==m]
        tot=lambda k:sum(int(r[k])for r in a)
        good=[r for r in a if int(r['exact'])]
        bad=[r for r in good if not int(r['exact_grouping'])]
        errors.append(dict(method=m,video_category_exact=len(good),exact_grouping=tot('exact_grouping'),
           category_exact_but_grouping_error=len(bad),missed_actor_actions=tot('actor_gt')-tot('actor_strict'),
           beyond_predicted_count=tot('actor_gt')-tot('count_tp'),
           strict_gap_below_count=tot('count_tp')-tot('actor_strict'),
           ambiguity=tot('actor_inclusive')-tot('actor_strict'),
           extra_actor_actions=tot('actor_pred')-tot('actor_strict'),
           multi_actors_grouped=tot('whole_multi'),multi_actors=tot('multi_actors'),
           example_videos='|'.join(q['video']for q in bad)))
    table(folder/'error_types.csv',errors)
    print('SCENES',cams,'strategies',len(methods))
def geometry(base,extra,folder,methods):
    videos=sorted(r['video']for r in tab(folder/'per_video.csv') if r['method']=='full')
    cells=[]
    for k in (101,202):
        tests=[m for m in methods if m.endswith('_'+str(k))]
        stats=defaultdict(list)
        for v in videos:
            def get(m):
                p=policy_file(base,extra,v,m)
                ix=np.load(p.with_name(p.stem+'_indices.npy'),allow_pickle=False)
                out=np.zeros((len(ix)//k)*405,bool);out[ix]=True
                return out.reshape(-1,405)
            maps={m:get(m)for m in tests}
            name=lambda m:m+'_'+str(k)
            s,n=[maps[name(p)] for p in ('semantic','norm')]
            parts=[s&n,s&~n,~s&n,~(s|n)]
            for m,keep in maps.items():
                vals=[(keep&z).sum(1) for z in parts]
                assert np.all(sum(vals)==k)
                diffs=[(keep&~maps[name(p)]).sum(1)for p in ('semantic','norm','outside')]
                if name('mix50')in maps:diffs.append((keep&~maps[name('mix50')]).sum(1))
                stats[m].append(np.stack(vals+diffs,axis=1))
        for m,ll in stats.items():
            x=np.concatenate(ll);assert len(x)==3093
            avg=x.mean(0)
            cols=['A','B','C','D','new_vs_semantic','new_vs_norm','new_vs_outside','new_vs_mix50']
            cells.append(dict(method=m,k=k,pairs=len(x),**dict(zip(cols,avg)),
              identical_to_semantic=int((x[:,4]==0).sum()),identical_to_norm=int((x[:,5]==0).sum())))
    table(folder/'mask_analysis.csv',cells)

def evidence(extra,folder):
    a=tab(folder/'support.csv')
    probes=tab(folder/'candidate_interventions.csv')
    meta=read(folder/'matrix.json')
    first={q['concept']:q for q in tab(extra/'1_norm'/'overview.csv')}
    mat=[]
    for h in 'ABC':
        with np.load(folder/f'fold_{h}.npz')as z:
            assert list(z['ids'])==list(meta['concepts'])
            w=z['W'].astype(float)
            mat.append(w/np.linalg.norm(w,axis=1,keepdims=True))
    stability=np.stack([np.sum(mat[i]*mat[j],axis=1) for i,j in [(0,1),(1,2),(0,2)]])
    similarity=np.mean([m@m.T for m in mat],axis=0)
    np.fill_diagonal(similarity,-np.inf)
    out=[]
    for c,info in meta['concepts'].items():
        rows=[q for q in a if q['concept']==c]
        assert sorted(q['fold']for q in rows)==list('ABC')
        paired=[q for q in rows if q['held_auc'] and int(q['positive_videos'])>0]
        supported=[q for q in paired if min(int(q[f])for f in ['positive_videos','negative_videos','held_positive','held_negative'])>=2]
        def avg(rr,f):return np.mean([float(q[f])for q in rr]) if rr else ''
        def count(f):return sum(int(q[f])for q in rows)
        jobs=[r for r in probes if r['concept']==c]
        def trial(f,g):
            vs=defaultdict(list)
            for r in jobs:vs[r['video']].append(float(r[f])-float(r[g]))
            return np.mean([np.mean(z)for z in vs.values()])if vs else ''
        pilot=c in first
        j=list(meta['concepts']).index(c)
        closest=int(similarity[j].argmax())
        out.append(dict(id=c,zh=info['semantic_zh'],scope='pilot' if pilot else 'candidate',
              fold_cosine=float(stability[:,j].mean()),closest_direction=list(meta['concepts'])[closest],
              closest_mean_cosine=float(similarity[j,closest]),
              positive_videos=count('held_positive'),negative_videos=count('held_negative'),
              folds_with_examples=sum(int(q['positive_videos'])>0 for q in rows),
              context_only_folds=sum(q['mode']=='context_only' for q in rows),
              evaluable_folds=int(first[c]['folds']) if pilot else len(paired),
              two_per_sign_folds='' if pilot else len(supported),
              raw_auc=first[c]['raw_auc'] if pilot else avg(paired,'held_auc'),
              norm_auc=first[c]['norm_auc'] if pilot else avg(paired,'norm_auc'),
              matched_auc=first[c]['matched_auc'] if pilot else avg(paired,'matched_auc'),
              coverage=first[c]['raw_coverage'] if pilot else avg(paired,'top20'),
              candidate_questions=len(jobs),candidate_videos=len({q['video']for q in jobs}),
              drop_contrast=trial('drop_raw','drop_matched'),
              margin_diff_101=trial('margin62_101','margin12_101'),margin_diff_202=trial('margin62_202','margin12_202')))
    assert len(out)==62
    table(folder/'evidence.csv',out)
    effects=[]
    for cutoff in (0,1,2):
        keys={(q['concept'],q['fold']) for q in a if min(int(q[k])for k in
           ('positive_videos','negative_videos','held_positive','held_negative'))>=cutoff}
        subset=[q for q in probes if (q['concept'],q['fold'])in keys]
        for l,b in [('drop_raw','drop_matched'),('margin62_101','margin12_101'),('margin62_202','margin12_202')]:
            by=defaultdict(list)
            for q in subset:by[q['video']].append(float(q[l])-float(q[b]))
            v=np.array([np.mean(by[k]) for k in sorted(by)])
            boot=np.random.default_rng(61127).choice(v,(10000,len(v))).mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            effects.append(dict(min_fit_and_held_per_sign=cutoff,metric=l+'-'+b,questions=len(subset),
                concepts=len({q['concept']for q in subset}),videos=len(v),mean=v.mean(),low=lo,high=hi))
    table(folder/'candidate_effects.csv',effects)
    print('EVIDENCE',Counter((r['scope'],r['evaluable_folds']) for r in out))
def run(stage,local):
    base,extra=paths(ROOT/'results' if local else None)
    folder=extra/STAGES[stage][0]
    methods=[r['method']for r in tab(folder/'summary.csv')if r['subset']=='all']
    scene_check(folder,methods)
    geometry(base,extra,folder,methods)
    if stage==4:evidence(extra,folder)
    print('CHECKS DONE',stage)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=int,choices=STAGES)
    p.add_argument('--local',action='store_true')
    args=p.parse_args()
    run(args.stage,args.local)
