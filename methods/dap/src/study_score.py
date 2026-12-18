"""Hash-locked blinded-identifier review, paired scoring and coverage for follow-up experiments."""
import argparse,sys,os
import whole_score as w
import whole_coverage as geo
from whole_score import read,table,write,sha,decoded,key,metrics,det,LABELS,ROOT
from whole_review import render,submit
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
STAGES={2:('2_replace',['outside']),3:('3_hybrid',['mix75','mix50','mix25','near']),4:('4_expand',['extend'])}
FULL=ROOT/'outputs'/'main'/'whole'
NXT=ROOT/'outputs'/'next'
def paths(root):
    return ((root/'whole'),(root/'next')) if root is not None else (FULL,NXT)
def newmeth(step):
    return [p+'_'+str(k)for k in [101,202]for p in STAGES[step][1]]
def policy_file(base,extra,v,m):
    if m in w.METHODS:return base/'videos'/v/(m+'.json')
    step=next(s for s in STAGES if m in newmeth(s))
    return extra/STAGES[step][0]/'videos'/v/(m+'.json')
def samples(base,extra,step,refs,complete):
    methods=newmeth(step)
    rows={}
    for v,ref in sorted(refs.items()):
        if not ref['usable']:continue
        files=[policy_file(base,extra,v,m)for m in methods]
        if not all(x.exists()for x in files):
            if complete:raise FileNotFoundError(v)
            continue
        for m,p in zip(methods,files):
            r=read(p)
            assert r['video']==v and r['v5_hash']==w.V5 and r['fold']==ref['fold']
            rows[v,m]=r
    items=defaultdict(dict)
    for (v,m),r in rows.items():
        items[v]
        for a in decoded(r)[1]:
            if set(a['labels'])&set(refs[v]['labels']):
                items[v][key(v,a)]={k:a[k]for k in ('desc','detail','labels')}
    return rows,{v:dict(sorted(it.items()))for v,it in sorted(items.items())}
def marks_before(base,extra,refs,step):
    marks={}
    for p in [base/'identity_review.json']+[extra/STAGES[i][0]/'identity_review.json' for i in range(2,step)]:
        book=read(p)
        for v,r in book.items():
            assert len(r['codes'])==len(r['keys'])
            for k,t in zip(r['keys'],r['codes']):
                assert marks.setdefault(k,t)==t
    return marks
def load_suite(base,extra,stage,refs,final):
    src=extra/STAGES[stage][0]
    marks=marks_before(base,extra,refs,stage)
    rows,all_items=samples(base,extra,stage,refs,final)
    fresh={v:{k:a for k,a in it.items() if k not in marks}for v,it in all_items.items()}
    book=read(src/'identity_review.json')if(src/'identity_review.json').exists()else{}
    for v in book:
        assert v in fresh
        marks.update(w.mark_codes(refs,{v:fresh[v]},book))
    todo=[v for v,z in fresh.items() if z and v not in book]
    print('stage',stage,'ready',len(all_items),'awaiting',len(todo),'new candidates',sum(len(fresh[v]) for v in todo),
          'reused',sum(map(len,all_items.values()))-sum(map(len,fresh.values())),flush=True)
    if final:assert not todo
    return src,rows,marks,fresh,book,todo
def collect(base,extra,stage,refs):
    rows={};marks={}
    for i in range(2,stage+1):
        src,part,marks,*_=load_suite(base,extra,i,refs,True)
        rows.update(part)
    for k,r in w.load(base,refs).items():
        if refs[k[0]]['usable']:rows[k]=r
    return src,rows,marks
def paired(vs,zs,comparisons):
    ix=np.random.default_rng(61127).integers(len(vs),size=(10000,len(vs)))
    out=[]
    def alpha(m):
        a=lambda k:np.array([zs[v,m][k]for v in vs])
        measures=[('category_f1',a('tp')*2,a('gt')+a('pred')),
            ('strict_f1',a('actor_strict')*2,a('actor_gt')+a('actor_pred')),
            ('inclusive_f1',a('actor_inclusive')*2,a('actor_gt')+a('actor_pred')),
            ('whole_actor_f1',a('whole_actors')*2,a('actors')+a('predicted_entries')),
            ('exact',a('exact'),np.ones(len(vs)))]
        return {name:(num.sum()/den.sum(),num[ix].sum(1)/den[ix].sum(1),num/den)for name,num,den in measures}
    for m,ref in comparisons:
        x,y=alpha(m),alpha(ref)
        for name,(a,b,c) in x.items():
            low,high=np.quantile(b-y[name][1],[.025,.975])
            z=c-y[name][2]
            out.append(dict(method=m,reference=ref,metric=name,n=len(vs),delta=a-y[name][0],low=low,high=high,
                        wins=int((z>0).sum()),ties=int((z==0).sum()),losses=int((z<0).sum())))
    return out
def audit_masks(base,extra,rows,methods,vs):
    for v in vs:
        ref=rows[v,'full']
        for m in methods:
            r=rows[v,m]
            assert ref['frame_indices']==r['frame_indices'] and r['grid']==[27,15] and r['policy']==m.rsplit('_',1)[0]
            assert r['visual_full']==ref['visual_full'] and r['v5_hash']==w.V5 and r['prompt_tokens']==ref['prompt_tokens']-ref['visual_full']+r['visual_kept']
            if m=='full':continue
            k=int(m.split('_')[-1])
            p=policy_file(base,extra,v,m)
            ix=np.load(p.with_name(p.stem+'_indices.npy'),allow_pickle=False)
            assert len(ix)==r['visual_kept']==ref['visual_full']//405*k
            assert ix[0]>=0 and ix[-1]<ref['visual_full'] and np.all(np.diff(ix)>0) and np.all(np.bincount(ix//405)==k)
def coverage(base,extra,dest,methods,rows):
    data=defaultdict(list)
    for ann in w.jl(ROOT/'data/annotations.jsonl'):
        if ann['kind']=='main':data[ann['video']].append(ann)
    cov=defaultdict(lambda:defaultdict(list))
    for v,aa in data.items():
        masks={}
        for m in methods:
            one=np.ones(rows[v,m]['visual_full'],bool)
            if m!='full':
                p=policy_file(base,extra,v,m)
                one[:]=False;one[np.load(p.with_name(p.stem+'_indices.npy'))]=True
            masks[m]=one.reshape(-1,405)
        for a in aa:
            ti=a['time_group'];f=a['frames']
            assert [q['frame']for q in f]==rows[v,'full']['frame_indices'][2*ti:2*ti+2]
            for c in geo.CONCEPTS:
                if any(c not in u['boxes_xyxy'] or u['labels'][c]!=1 for u in f):continue
                box=np.mean([geo.rectangle(u['boxes_xyxy'][c]) for u in f],axis=0)
                for m in methods:
                    area=box@masks[m][ti]
                    for act in ('all',a['source_action']):cov[act,c,m][v].append(area)
    out=[dict(action=act,concept=c,region=geo.CONCEPTS[c],method=m,videos=len(g),pairs=sum(map(len,g.values())),
               coverage=float(np.mean([np.mean(areas)for areas in g.values()]))) for (act,c,m),g in sorted(cov.items())]
    table(dest/'coverage.csv',out)
def score(base,extra,stage,refs):
    dest,rows,marks=collect(base,extra,stage,refs)
    vs=sorted(v for v,ref in refs.items() if ref['usable'])
    methods=['full']+[m for k in [101,202]for m in ['semantic_'+str(k),'norm_'+str(k),'uniform_'+str(k),'random_'+str(k)]+[m for i in range(2,stage+1)for m in newmeth(i)if m.endswith(str(k))]]
    assert len(rows)==len(vs)*len(methods) and len(vs)==100
    audit_masks(base,extra,rows,methods,vs)
    zs={};cl={};records=[];summary=[];perclass=[];bad=[]
    for v in vs:
        for m in methods:
            a=rows[v,m]
            zs[v,m],cl[v,m]=det(v,m,a,refs[v],marks,records)
            if not decoded(a)[3]:bad.append(dict(video=v,method=m,stop=a['stop'],tokens=a['n_generated']))
    sub={'all':vs,'new96':[v for v in vs if v not in w.PILOT],
         'valid_common':[v for v in vs if all(zs[v,m]['valid'] for m in methods)],
         'single':[v for v in vs if len(refs[v]['actors'])==1],
         'multiple':[v for v in vs if len(refs[v]['actors'])>1],
         **{f:[v for v in vs if refs[v]['fold']==f]for f in 'ABC'}}
    old=w.METHODS
    try:
        w.METHODS=methods
        for name,subset in sub.items():w.aggregate(name,subset,zs,cl,summary,perclass)
    finally:w.METHODS=old
    comparisons=[]
    for k in [101,202]:
        f=lambda p:p+'_'+str(k)
        if stage==2:comparisons.extend([(f('semantic'),f('outside')),(f('norm'),f('outside')),(f('semantic'),f('norm'))])
        elif stage==3:
            comparisons.extend((f(p),alt) for p in STAGES[3][1]for alt in ('full',f('semantic'),f('norm')))
            comparisons.append((f('near'),f('mix50')))
        else:
            comparisons.extend((f('extend'),alt)for alt in ('full',f('semantic'),f('norm'),f('outside'),f('mix75'),f('mix50'),f('mix25'),f('near')))
    ci=paired(vs,zs,comparisons)
    for name,data in [('summary',summary),('per_class',perclass),('actors',records),('per_video',list(zs.values())),('paired',ci)]:
        table(dest/(name+'.csv'),data)
    check=read(dest/'checks.json')
    assert check['runs']==len(newmeth(stage))*100
    write(dest/'audit.json',dict(eligible=len(vs),methods=methods,invalid=bad,scored=len(rows),unique_reviewed=len(marks),
                               previous_summary_sha=sha(base/'summary.csv'),primary='strict_f1',nresamples=10000))
    coverage(base,extra,dest,methods,rows)
    for s in summary[:len(methods)]:
        print(s['method'],s['n'],s['valid'],s['exact'],*[round(s[k],4) for k in ('category_f1','strict_f1','inclusive_f1','whole_actor_f1')])
    print('SCORING DONE',stage)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('step',type=int,choices=STAGES);ap.add_argument('--local',action='store_true')
    ap.add_argument('--score',action='store_true');ap.add_argument('--limit',type=int,default=6)
    ap.add_argument('--grade',nargs='+');ap.add_argument('--videos',nargs='+')
    args=ap.parse_args()
    base,extra=paths(ROOT/'results' if args.local else None)
    refs=read(base/'reference.json')
    if args.score:score(base,extra,args.step,refs);return
    dest,rows,marks,pending,book,todo=load_suite(base,extra,args.step,refs,False)
    if args.grade:
        submit(refs,pending,book,dict(s.split('=',1)for s in args.grade))
        write(dest/'identity_review.json',book)
    else:render(refs,pending,args.videos or todo[:args.limit])
if __name__=='__main__':main()
