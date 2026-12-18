"""Evaluate reported categories, multiplicities and instance-linked action pairs separately."""
from review import *
import numpy as np
def div(x,y):return x/y if y else 0.
def pr(tp,p,g):
    return {'precision':div(tp,p),'recall':div(tp,g),'F1':div(2*tp,p+g)}
def pervideo(v,r,ref,method,marks,scope,actorlog):
    filterl=set
    gt={t:filterl(a['labels']) for t,a in ref['actors'].items() if filterl(a['labels'])}
    pairs={(t,c) for t,cs in gt.items()for c in cs}
    truth=filterl(ref['labels'])
    ans=r['answers'][method]
    cs,actors,valid,schema=decode(ans)
    cs=filterl(cs)
    pred=Counter();matched=set();possible=set();whole=set();entries=0
    for i,a in enumerate(actors,1):
        action=filterl(a['ls'])
        entries+=1
        pred.update(action)
        k=key(v,a);mark=marks.get(k,'-');t=mark.lstrip('?')
        if t in gt:
            hit={(t,c) for c in gt[t]&action}
            possible.update(hit)
            if not mark.startswith('?'):
                matched.update(hit)
                if action==gt[t]:whole.add(t)
        if scope=='reviewed101':
            actorlog.append(dict(video=v,method=method,idx=i,actor=k,match=mark,reviewed=int(k in marks),
                             prediction=a['desc'],description=a['detail'],reason=a['why'],labels='|'.join(sorted(action)),
                             reference=ref['actors'][t]['desc'] if t in gt else '',gt_classes='|'.join(sorted(gt.get(t,[])))))
    count=Counter(c for t,c in pairs);upper=pred&count
    assert len(matched)<=len(possible)<=sum(upper.values())
    cases={}
    for c in labels:
        cases[c]=dict(gt=count[c],pred=pred[c],hits=sum(cc==c for t,cc in matched),possible=sum(cc==c for t,cc in possible),cap=upper[c],
                      vgt=int(c in truth),vpred=int(c in cs),vtp=int(c in truth&cs))
    res=dict(scope=scope,method=method,video=v,valid=int(valid),schema=int(schema),eos=int(ans['eos']),tokens=ans['tokens'],
             gt_classes='|'.join(sorted(truth)),pred_classes='|'.join(sorted(cs)),
             category_exact=int(valid and cs==truth),category_tp=len(cs&truth),category_gt=len(truth),category_pred=len(cs),
             count_exact=int(valid and pred==count),count_and_n_exact=int(valid and pred==count and len(gt)==entries),
             object_exact=int(valid and len(whole)==entries==len(gt)),pair_exact=int(valid and len(matched)==len(pairs)==sum(pred.values())),
             subject_gt=len(gt),subject_pred=entries,subject_tp=len(whole),gt=len(pairs),pred=sum(pred.values()),tp=len(matched),possible=len(possible),cap=sum(upper.values()),
             full_tokens=r['visual'],kept=r['kept'],retention=r['kept']/r['visual'])
    return res,cases
def summarize(rows):
    s=lambda k:sum(r[k] for r in rows)
    n=len(rows);result=dict(n=n,valid_json=s('valid'),schema=s('schema'),eos=s('eos'),gt_subjects=s('subject_gt'),pred_subjects=s('subject_pred'),
         full_subject_tp=s('subject_tp'),gt_pairs=s('gt'),pred_pairs=s('pred'),id_hits=s('tp'),ambiguous_included_hits=s('possible'),count_upper_hits=s('cap'),
         visual=s('full_tokens'),kept=s('kept'),keep_ratio=s('kept')/s('full_tokens'))
    for k in ['category_exact','count_exact','count_and_n_exact','object_exact','pair_exact']:
        result[k+'_n']=s(k);result[k]=s(k)/n
    for prefix,hit,den,g in [('class','category_tp','category_pred','category_gt'),('id','tp','pred','gt'),('inclusive','possible','pred','gt'),('count','cap','pred','gt'),('whole_subject','subject_tp','subject_pred','subject_gt')]:
        result.update({prefix+'_'+k:v for k,v in pr(s(hit),s(den),s(g)).items()})
    return result
def validate(runs):
    import hashlib
    configs=[load(HERE/'run'/f'config{i}.json') for i in range(2)]
    assert configs[0]['signature']==configs[1]['signature'] and configs[0]['gpu']!=configs[1]['gpu']
    conf=configs[0];prompt=(HERE/'prompt.txt').read_text(encoding='utf8').strip()
    assert conf['prompt_sha']==hashlib.sha256(prompt.encode()).hexdigest()
    assert conf['query']==', '.join(labels)
    assert conf['script_sha']==hashlib.sha256((HERE/'infer.py').read_bytes()).hexdigest()
    assert sorted(configs[0]['videos']+configs[1]['videos'])==sorted(runs)
    assert conf['variants']==methods and conf['query_shape']==[len(conf['query_ids']),4096]
    assert conf['query_shape'][0] <= 50
    assert conf['selector']['semantic_retention_ratio']==.10
    assert sorted(configs[0]['videos']+configs[1]['videos'])==sorted(runs)
    timing=[];group_rows=[]
    for v,r in sorted(runs.items()):
        assert v in configs[r['rank']]['videos'] and r['video']==v and r['signature']==conf['signature']
        T=len(r['ns'])//2
        assert 2*T==len(r['ns']) and r['visual']==T*405 and r['kept']==round(r['visual']*.10)
        assert set(r['answers'])==set(methods)
        for ans in r['answers'].values():
            try: obj=json.loads(ans['text'])
            except ValueError:obj=None
            assert obj==ans['parsed']
        result=dict(video=v,rank=r['rank'],frames=2*T,groups=T,visual=r['visual'],kept=r['kept'],common=r['overlap'],
            **{k:r[k] for k in ('encode_s','select_s','prefill_four_s','decode_four_s','peak_gb')})
        with np.load(HERE/'run'/f'{v}.npz',allow_pickle=False) as z:
            trace=[];alloc=[]
            for prefix in ('mean','patch'):
                ix=z[prefix+'_keep']
                assert len(ix)==r['kept'] and np.all(np.diff(ix)>0)
                assert ix[0]>=0 and ix[-1]<r['visual']
                counts=np.bincount(ix//405,minlength=T)
                assert np.all(counts>=1)
                alloc.append(counts)
                trace.append(z[prefix+'_rel'])
                assert trace[-1].shape==(T,) and np.isfinite(trace[-1]).all()
                parts=[]
                for role in ('context','object','motion'):
                    coords=z[prefix+'_'+role]
                    assert len(coords)==r['role_counts'][prefix][role]
                    assert np.all((coords>=0)&(coords<np.array([T,405])))
                    result[prefix+'_'+role]=len(coords)
                    parts.extend((coords[:,0]*405+coords[:,1]).tolist())
                assert sorted(parts)==ix.tolist()
            assert len(np.intersect1d(z['mean_keep'],z['patch_keep']))==r['overlap']
            assert np.array_equal(z['mean_context'],z['patch_context'])
            diff=alloc[1]-alloc[0]
            result['changed_groups']=int(np.count_nonzero(diff))
            result['moved_budget']=int(np.abs(diff).sum()//2)
            for i in range(T):
                group_rows.append(dict(video=v,group=i,frame0=r['ns'][2*i],frame1=r['ns'][2*i+1],
                    mean_score=float(trace[0][i]),patch_score=float(trace[1][i]),
                    mean_budget=int(alloc[0][i]),patch_budget=int(alloc[1][i]),change=int(diff[i])))
        timing.append(result)
    table(HERE/'timing.csv',timing)
    table(HERE/'group_scores.csv',group_rows)
    return dict(clips=len(runs),queries=4*len(runs),model=conf['model'],query=conf['query'],
        query_tokens=len(conf['query_ids']),commit=conf['version'],masks_verified=2*len(timing),
        per_rank=[len(c['videos']) for c in configs],max_peak_gb=max(t['peak_gb'] for t in timing),
        same_masks=sum(t['common']==t['kept']for t in timing),
        totals={k:sum(t[k] for t in timing) for k in ('visual','kept','groups','common','changed_groups','moved_budget',
            'mean_context','mean_object','mean_motion','patch_context','patch_object','patch_motion')})
def main():
    ref,runs,q=dataset()
    assert len(runs)==107 and set(runs)==set(ref)
    integrity=validate(runs)
    book=load(HERE/'identity_review.json')
    assert set(book)==set(q),sorted(set(q)-set(book))
    marks=audit(ref,q,book)
    integrity['judged_outputs']=len(marks)
    integrity['judgment_codes']=dict(Counter(marks.values()))
    notes=[];actors=[];vc=[];details=[];all_cases=[]
    for v,r in runs.items():
        for m in methods:
            ans=r['answers'][m];css,aa,valid,ok=decode(ans)
            notes.append(dict(video=v,method=m,scored=int(ref[v]['scored']),excluded=ref[v]['excluded'],duplicate=int(ref[v]['duplicate']),eos=int(ans['eos']),valid_json=int(ans['parsed'] is not None),valid=int(valid),schema_ok=int(ok),n_tokens=ans['tokens'],categories='|'.join(css),n_pred=len(aa),raw=ans['text']))
    table(HERE/'predictions.csv',notes)
    for scope in ('reviewed101','reviewed100'):
        vs=[v for v,r in ref.items() if (r['reviewed'] if scope.startswith('reviewed') else r['scored']) and
            (not r['duplicate'] or scope=='reviewed101')]
        assert len(vs)==int(scope[-3:])
        for m in methods:
            group=[pervideo(v,runs[v],ref[v],m,marks,scope,actors) for v in vs]
            rr=[a for a,b in group];details.extend(rr)
            for c in group[0][1]:
                sums=sum((Counter(x[c])for _,x in group),Counter())
                out=dict(scope=scope,method=m,label=c,**{k:sums[k] for k in group[0][1][c]})
                out.update(pr(sums['hits'],sums['pred'],sums['gt']))
                out.update(count_upper_recall=div(sums['cap'],sums['gt']),video_recall=div(sums['vtp'],sums['vgt']))
                vc.append(out)
            all_cases.append(dict(scope=scope,method=m,**summarize(rr)))
    table(HERE/'summary.csv',all_cases);table(HERE/'per_category.csv',vc);table(HERE/'per_video.csv',details);table(HERE/'actors.csv',actors)
    integrity.update(legal_json=sum(x['valid_json'] for x in notes),schema_ok=sum(x['schema_ok'] for x in notes),eos=sum(x['eos'] for x in notes))
    write(HERE/'validation.json',integrity)
    write(HERE/'summary.json',all_cases)
    for x in all_cases:
        print(x['scope'],x['method'],x['category_exact_n'],x['count_exact_n'],x['object_exact_n'],x['id_hits'],x['pred_pairs'],x['gt_pairs'],round(x['id_F1'],4))
if __name__=='__main__':main()
