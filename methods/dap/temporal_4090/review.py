from pathlib import Path
from collections import defaultdict,Counter
import sys,hashlib,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import whole_score as w
from whole_review import render,submit
from study_score import paths,marks_before,paired
from bind_local import tab
from policy import K,METHODS,CUES
local='--local' in sys.argv
base,extra=paths(ROOT/'results'if local else None)
prior=ROOT/('results/binding/gpu' if local else 'outputs/binding')
D=ROOT/('results/temporal_4090' if local else 'outputs/temporal_4090')
V=tuple(w.read(D/'selection_spec.json')['dev'])
refs=w.read(base/'reference.json')
prev=marks_before(base,extra,refs,5)
for v,r in w.read(prior/'identity_review.json').items():
    for k,t in zip(r['keys'],r['codes']):
        assert prev.setdefault(k,t)==t
bookpath=D/'identity_review.json'
def new(v,supp=False):
    a={}
    source=D/'supplement'if supp else D
    paths0=sorted((source/'videos'/v).glob('*.json'))
    if len(paths0)!=16:raise SystemExit(f'{v} not ready: {len(paths0)}')
    for p in paths0:
        r=w.read(p)
        assert r['v5_hash']==w.V5 and r['video']==v and r['fold']==refs[v]['fold']
        for actor in w.decoded(r)[1]:
            k=w.key(v,actor)
            if k not in prev and set(actor['labels'])&set(refs[v]['labels']):
                val={q:actor[q] for q in ['desc','detail','labels']}
                assert a.setdefault(k,val)==val
    if supp:
        registered=w.read(bookpath)if bookpath.exists() else {}
        for key in registered.get(v,{}).get('keys',[]):a.pop(key,None)
    return dict(sorted(a.items()))
def run():
    supp='--extra' in sys.argv
    dst=D/'supplement'/'identity_review.json'if supp else bookpath
    book=w.read(dst)if dst.exists()else{}
    for arg in sys.argv[1:]:
        if arg in ('--local','--extra'):continue
        v,sep,codes=arg.partition('=')
        assert v in V
        z={v:new(v,supp)}
        if sep:
            submit(refs,z,book,{v:codes})
            print('accepted',v,len(z[v]))
            w.write(dst,book)
        else:render(refs,z,[v])
if __name__=='__main__':run()

