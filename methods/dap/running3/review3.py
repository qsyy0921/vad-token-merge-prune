"""Reuse exact existing object judgments, review only new descriptions, then call the original scorer."""
import sys,csv,json,collections,hashlib,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import whole_score as ws
from whole_score import read,decoded,key,write,det,table,metrics
from whole_review import SHORT,CODES,brief
R=ROOT/'results/running3'
if not (R/'videos').exists():R=ROOT/'outputs/running3'
BASE=ROOT/'results'
if not (BASE/'whole/reference.json').exists():BASE=ROOT/'outputs/main'
W=BASE/'whole'
REF=read(W/'reference.json')
VS=sorted([v for v,z in REF.items() if z['usable']])
DEV=('01_0026','03_0033','04_0046','05_0017','05_0023','07_0006','07_0049')
def keys():
    mapping={}
    for b in ('whole','next/2_replace','next/3_hybrid','next/4_expand','binding/gpu','temporal_4090','temporal_4090/supplement'):
        p=BASE/b/'identity_review.json'
        if not p.exists():continue
        for v,items in read(p).items():
            for i,x in zip(items['keys'],items['codes']):
                if i in mapping:
                    if mapping[i]!=x:raise ValueError((v,i,mapping[i],x))
                mapping[i]=x
    return mapping
def collect():
    outs={};items=collections.defaultdict(dict)
    for p in sorted((R/'videos').glob('*/*_202.json')):
        v=p.parent.name; m=p.stem
        q=read(p);gt=REF[v]
        assert v in VS and q['v5_hash']==ws.V5
        assert q['policy']==m[:-4] and v==q['video']
        with np.load(R/f'plans/{v}.npz')as a:
            assert q['frame_indices']==a['ns'].tolist()
            idx=np.flatnonzero(np.unpackbits(a[m],axis=1,count=405,bitorder='little'))
            assert len(idx)==q['visual_kept']==len(a['ns'])//2*202
            assert np.array_equal(idx,np.load(p.with_name(m+'_indices.npy')))
        outs[v,m]=q
        for z in decoded(q)[1]:
            if set(z['labels'])&set(gt['labels']):
                items[v][key(v,z)]={k:z[k] for k in ('labels','desc','detail')}
    return outs,{v:dict(sorted(z.items()))for v,z in sorted(items.items())}
def review(out,items,prev,grades):
    resolved={k:x for arr in items.values() for k in arr if (x:=prev.get(k))is not None}
    for line in grades:
        ident,choice=line.split('=')
        assert ident not in resolved or resolved[ident]==CODES[choice]
        assert any(ident in arr for arr in items.values())
        resolved[ident]=CODES[choice]
    for v,arr in items.items():
        needed={k:a for k,a in arr.items()if k not in resolved}
        if needed:
            print(v)
            for name,a in REF[v]['actors'].items():
                print(name,brief(a['labels']),a['desc'][:72],(a['route']or '')[:48])
            for k,q in needed.items():
                print(k,brief(q['labels']),q['desc'],q['detail'].replace(q['desc'],'~')[:110])
    print('reviewed',len(resolved),'of',sum(map(len,items.values())),'outputs',len(out))
    return resolved
def compute(out,items,resolved,method_sets):
    saved={v:dict(keys=list(a),codes=[resolved[k]for k in a]) for v,a in items.items()}
    ws.mark_codes(REF,items,saved)
    write(R/'identity_review.json',saved)
    rec=[];outcomes={};class_rows={};su=[];pc=[];diffs=[];changes=[]
    for v in VS:
        for m in ('full','semantic_202'):
            raw=read(W/f'videos/{v}/{m}.json')
            out[v,'old_'+m]=raw
    prior=read(W/'identity_review.json')
    marks={k:c for block in prior.values() for k,c in zip(block['keys'],block['codes'])}
    for (v,m),row in sorted(out.items()):
        outcomes[v,m],class_rows[v,m]=det(v,m,row,REF[v],marks if m.startswith('old_') else resolved,rec)
    for split,vs,meth in method_sets:
        ws.METHODS=meth
        ws.aggregate(split,vs,outcomes,class_rows,su,pc)
        if split=='all':
            for baseline in ['old_full','old_semantic_202']:
                for scope in ['running','all']:
                    for label in ['class','object']:
                        hit,den=('tp','pred') if label=='class'else('actor_strict','actor_pred')
                        gt='gt'if label=='class'else'actor_gt'
                        def vals(m):
                            a=[class_rows[v,m]['running']if scope=='running'else outcomes[v,m]for v in vs]
                            return np.array([(q[hit]*2,q[gt]+q[den])for q in a],float)
                        a,b=vals('event_202'),vals(baseline)
                        def score(x):return x[...,0]/np.maximum(1,x[...,1])
                        rng=np.random.default_rng(61127)
                        ix=rng.integers(0,len(vs),(10000,len(vs)))
                        d=score(a[ix].sum(1))-score(b[ix].sum(1))
                        lo,hi=np.quantile(d,[.025,.975])
                        diffs.append(dict(baseline=baseline,scope=scope,metric=label+'_f1',delta=float(score(a.sum(0))-score(b.sum(0))),low=lo,high=hi))
            for v in vs:
                d=dict(video=v,labels='|'.join(REF[v]['labels']),n_runners=class_rows[v,'old_full']['running']['actor_gt'])
                for m in meth:
                    z=class_rows[v,m]['running']
                    d[m+'_pred']=z['pred'];d[m+'_strict']=z['actor_strict']
                    d[m+'_labels']=outcomes[v,m]['pred_labels']
                changes.append(d)
    table(R/'per_video.csv',list(outcomes.values()))
    table(R/'per_class.csv',pc);table(R/'actors.csv',rec)
    table(R/'summary.csv',su);table(R/'paired.csv',diffs);table(R/'running_change.csv',changes)
    for x in pc:
        if x['label']=='running':
            print(x['subset'],x['method'],x['gt'],x['pred'],x['tp'],x['actor_gt'],x['actor_pred'],x['actor_strict'],round(x['strict_f1'],3))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mark',nargs='*',default=[])
    ap.add_argument('--finish',action='store_true')
    a=ap.parse_args()
    p=R/'new_marks.json'
    before=read(p) if p.exists()else {}
    out,items=collect();prev=keys()
    # Carry the final reviewed keys when scoring from a standalone copy of the results folder.
    if (R/'identity_review.json').is_file():
        marks=read(R/'identity_review.json')
        for z in marks.values():
            for k,x in zip(z['keys'],z['codes']):
                assert k not in prev or prev[k]==x
                prev[k]=x
    resolved=review(out,items,{**prev,**before},a.mark)
    if a.mark:
        fresh={k:x for k,x in resolved.items() if k not in prev}
        for v,arr in items.items():
            for k,q in arr.items():
                if k in fresh and fresh[k]!='-':assert set(REF[v]['actors'][fresh[k].lstrip('?')]['labels'])&set(q['labels'])
        write(p,{**before,**fresh})
    if a.finish:
        pset=['static_202','track_202','eventflat_202','motion_202','semantic_202']
        assert len(out)==135 and all((v,'event_202') in out for v in VS)
        assert all((v,m)in out for v in DEV for m in pset)
        assert sum(map(len,items.values()))==len(resolved)
        groups=[('all',VS,['old_full','old_semantic_202','event_202']),('dev7',DEV,['old_full','old_semantic_202',*pset,'event_202'])]
        compute(out,items,resolved,groups)
if __name__=='__main__':main()
