"""Hash-locked model output grading. No reference identities are used by window decoding."""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import whole_score as w
from whole_review import render,submit
from study_score import marks_before,paired,paths
from bind_core import MULTI,STORE,LOCAL,table,read
from bind_local import tab
def gather(base,extra,dest):
    refs=read(base/'reference.json')
    prev=marks_before(base,extra,refs,5)
    cfg=read(dest/'runs.json');items=defaultdict(dict);rows={}
    q=[('whole',v,dest,v) for v in MULTI]
    if cfg['windowed']:q.extend((p['name'],p['video'],dest/'windows'/p['name'],p['video'])for p in tab(dest/'windows.csv'))
    for scope,v,loc,_ in q:
        items[v]
        for p in sorted((loc/'videos'/v).glob('*.json')):
            r=read(p)
            assert r['v5_hash']==w.V5 and r['video']==v and r['fold']==refs[v]['fold']
            rows[v,p.stem,scope]=r
            for a in w.decoded(r)[1]:
                k=w.key(v,a)
                if k not in prev and set(a['labels'])&set(refs[v]['labels']):
                    items[v][k]={q:a[q]for q in ('desc','detail','labels')}
    assert len(rows)==cfg['runs']
    return refs,rows,prev,{v:dict(sorted(group.items())) for v,group in items.items()}
def score(refs,rows,marks,dest):
    methods=sorted({m for v,m,scope in rows if scope=='whole'})
    raw=[];cls={};zs={};scores=[];pc=[]
    for (v,m,scope),r in rows.items():
        if scope=='whole':zs[v,m],cls[v,m]=w.det(v,m,r,refs[v],marks,raw)
    old=w.METHODS
    try:
        w.METHODS=methods
        w.aggregate('multi_7',MULTI,zs,cls,scores,pc)
    finally:w.METHODS=old
    tests=[]
    for k in ['101','202']:
        for a,b in [('frame','replay'),('oracle_pmv','frame'),('oracle_joint','frame'),
            ('oracle_joint','shuffle_joint'),('oracle_joint','oracle_pmv'),('link_joint','link_pmv'),
            ('link_joint','replay'),('link_joint','oracle_joint')]:
            tests.append((a+'_'+k,b+'_'+k))
    table(dest/'whole_paired.csv',paired(MULTI,zs,tests));table(dest/'whole_summary.csv',scores)
    table(dest/'whole_class.csv',pc);table(dest/'whole_video.csv',list(zs.values()));table(dest/'whole_actors.csv',raw)
    # Upper-bound metric only. Correct category anywhere does not imply correct actor.
    # Union of strictly matched actions across windows, without an automatic merger.
    out=[]
    for m in ['replay_202','oracle_joint_202','link_joint_202']:
        for v in MULTI:
            for scope in ['whole','window']:
                runs=[r for (k,p,h),r in rows.items() if k==v and p==m and (h=='whole')==(scope=='whole')]
                if not runs:continue
                found=set();tied=defaultdict(set)
                for r in runs:
                    cats,aa,*_=w.decoded(r)
                    found.update(cats)
                    for a in aa:
                        s=marks.get(w.key(v,a),'-')
                        if s in refs[v]['actors']:tied[s].update(a['labels'])
                for s,obj in refs[v]['actors'].items():
                    target=set(obj['labels'])
                    if len(target)<2:continue
                    out.append(dict(video=v,subject=s,method=m,scope=scope,clips=len(runs),
                      category_recalled=int(target<=found),actor_recalled=int(target<=tied[s]),
                      actor_exact_union=int(target==tied[s]),target='|'.join(sorted(target)),observed='|'.join(sorted(tied[s]))))
    table(dest/'window_recall_upper.csv',out)
    print('SCORING READY',len(scores))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true');p.add_argument('--score',action='store_true')
    p.add_argument('--limit',type=int,default=2);p.add_argument('--grade',nargs='+')
    args=p.parse_args()
    base,extra=paths(w.ROOT/'results' if args.local else None)
    dest=LOCAL/'gpu' if args.local else STORE
    refs,rows,prev,items=gather(base,extra,dest)
    path=dest/'identity_review.json'
    book=read(path)if path.exists()else{}
    if args.grade:
        submit(refs,items,book,dict(s.split('=',1) for s in args.grade));w.write(path,book)
    done=w.mark_codes(refs,{v:items[v]for v in book},book)
    todo=[v for v,d in items.items()if d and v not in book]
    print('pending',len(todo))
    if not todo and args.score:score(refs,rows,{**prev,**done},dest)
    else:render(refs,items,todo[:args.limit])
