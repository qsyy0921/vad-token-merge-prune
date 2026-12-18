"""Summarize frozen outputs. V5 review is separate, post-generation and non-blind."""
from campus import *
from collections import Counter
import argparse
def loadcsv(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def mean(rs,k):return float(np.mean([float(r[k])for r in rs]))
def f1(tp,fp,fn):return 2*tp/(2*tp+fp+fn) if tp+fp+fn else 0
def analyze(P):
    fits=loadcsv(P/'fit_diagnostics.csv')
    assert len(fits)==36
    assert len(loadcsv(P/'scores'/'27x15_readouts.csv'))>0
    causal=sum([loadcsv(P/'intervention'/h/'cause.csv')for h in 'ABC'],[])
    suff=sum([loadcsv(P/'intervention'/h/'sufficiency.csv')for h in 'ABC'],[])
    trans=loadcsv(P/'transfer.csv')
    ts=[]
    for c in ['O01','P06','O02','P05']:
        t=[r for r in trans if r['concept']==c]
        ts.append(dict(concept=c,n=sum(int(r['n'])for r in t),**{key:mean(t,key)for key in ['crop_qa','crop_projection','full_projection']}))
    table(P/'transfer_macro.csv',ts)
    cs=[]
    for c in CFG['pilot']:
        rs=[r for r in causal if r['concept']==c]
        x=[]
        for k in sorted(set(r['id'] for r in rs)):
            q={r['policy']:float(r['drop'])for r in rs if r['id']==k}
            assert len(q)==7
            x.append(dict(semantic=q['semantic'],other=q['other'],low=q['low'],norm=q['norm'],random=np.mean([q['random'+str(i)]for i in range(3)])))
        diff=np.array([r['semantic']-r['random']for r in x])
        rng=np.random.default_rng(seed('paired_boot',c))
        boot=np.mean(rng.choice(diff,size=(10000,len(diff)),replace=True),axis=1)
        cs.append(dict(concept=c,n=len(x),**{k:mean(x,k)for k in x[0]},paired_delta=float(diff.mean()),
                       wins=int(sum(diff>0)),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
    table(P/'interventions.csv',cs)
    st=[]
    for ratio in ['0.75','0.5','0.25','0.1','0.05']:
        for pol in ['semantic','uniform','random0','norm']:
            sr=[r for r in suff if r['ratio']==ratio and r['policy']==pol]
            assert len(sr)==sum(x['n']for x in cs)
            st.append(dict(ratio=ratio,policy=pol,n=len(sr),**{k:mean(sr,k)for k in ['same','drop','abs_error','yes','base','changed']}))
    table(P/'budgets.csv',st)
    print('trials',[(r['concept'],r['n'],round(r['paired_delta'],3),r['wins'])for r in cs])
    print('repeated directions min cosine',min([float(x['repeat_cos'])for x in fits if x['repeat_cos']]or[0]))
def review(P,k=101):
    suffix='' if k==101 else '_'+str(k)
    review=read(ROOT/'configs'/f'pilot_review{suffix}.json')
    truth=jl(DS/'testing'/'ground_truth'/'subject_actions.jsonl')
    gtsets=read(DS/'testing'/'ground_truth'/'by_video.json')
    valids=set()
    out=[];score=[];objects=[]
    for pol in ['full','semantic','uniform','random','norm']:
        agg=Counter()
        for v,by in review.items():
            f=P/'videos'/v/(pol+('' if pol=='full'else f'_{k}')+'.json')
            r=read(f)
            assert r['fold']=='B'and r['video']==v and r['policy']==pol and r['strict_json']
            valids.add(r['v5_hash'])
            response=r['parsed'];pred=set(response['异常类别']);gt=set(gtsets[v])
            actorlist=response['异常对象'];matches=by[pol];assert len(actorlist)==len(matches)
            truthpairs={(t['主体'],t['类别'])for t in truth if t['视频']==v}
            num=sum(len(set(a['异常类别'])) for a in actorlist)
            definite=set();possible=set()
            for n,([target,note],obj) in enumerate(zip(matches,actorlist),1):
                for label in set(obj['异常类别']):
                    ref=(target.lstrip('?'),label)
                    if ref in truthpairs:
                        assert ref not in possible
                        possible.add(ref)
                        if not target.startswith('?'):definite.add(ref)
                objects.append(dict(video=v,policy=pol,entry=n,match=target,description=obj['对象描述'],
                          labels='|'.join(obj['异常类别']),detail=obj['异常具体描述'],note=note))
            count_tp=sum((Counter(l for a,l in truthpairs)&Counter(l for t in actorlist for l in set(t['异常类别']))).values())
            agg.update(dict(cat_tp=len(gt&pred),cat_fp=len(pred-gt),cat_fn=len(gt-pred),
                actor_tp=len(definite),actor_possible=len(possible),count_tp=count_tp,predicted=num,expected=len(truthpairs)))
            out.append(dict(video=v,policy=pol,gt='|'.join(sorted(gt)),predicted='|'.join(sorted(pred)),exact=int(gt==pred),
                 true_actors=len(truthpairs),pred_actors=num,strict_matches=len(definite),possible_inclusive=len(possible),
                 visual_full=r['visual_full'],visual_kept=r['visual_kept'],input_tokens=r['prompt_tokens'],output_tokens=r['n_generated'],
                 encoder_s=r['encoder_s'],selection_s=r['selection_s'],prefill_s=r['prefill_s'],llm_s=r['llm_s'],
                 wall_est_s=r['encoder_s']+r['selection_s']+r['llm_s'],peak_gib=r['peak_gib']))
        rs=[r for r in out if r['policy']==pol];den=agg['predicted']+agg['expected']
        score.append(dict(policy=pol,n=len(rs),exact=sum(r['exact']for r in rs),category_micro_f1=f1(agg['cat_tp'],agg['cat_fp'],agg['cat_fn']),
            actor_f1_strict=2*agg['actor_tp']/den,actor_f1_inclusive=2*agg['actor_possible']/den,count_f1_upper=2*agg['count_tp']/den,
            **dict(agg),**{f'mean_{k}':mean(rs,k)for k in ['output_tokens','encoder_s','selection_s','prefill_s','llm_s','wall_est_s']},
            visual_kept=sum(r['visual_kept']for r in rs),visual_full=sum(r['visual_full']for r in rs)))
    assert len(valids)==1
    table(P/f'video_detail{suffix}.csv',out)
    table(P/f'video_summary{suffix}.csv',score)
    table(P/f'actor_review{suffix}.csv',objects)
    for a in score:
        print(a['policy'],a['exact'],round(a['category_micro_f1'],3),round(a['actor_f1_strict'],3),round(a['actor_f1_inclusive'],3),round(a['mean_prefill_s'],3),round(a['mean_wall_est_s'],3))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--review',action='store_true',help='Only for this frozen 20-output V5 pilot.')
    args=ap.parse_args()
    analyze(OUT)
    if args.review:
        review(OUT)
        if (ROOT/'configs/pilot_review_202.json').exists():review(OUT,202)
