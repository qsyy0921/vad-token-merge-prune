from pathlib import Path
import sys,os,json,hashlib,csv
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import bind_score as b,whole_score as w
from bind_core import MULTI,regions
from bind_local import tab
from collections import defaultdict,Counter
import numpy as np
local='--local' in sys.argv
base,extra=b.paths(ROOT/'results' if local else None)
dest=b.LOCAL/'gpu' if local else b.STORE

from whole_review import render,submit
refs=w.read(base/'reference.json')
prev=b.marks_before(base,extra,refs,5)
bookpath=dest/'identity_review.json'
book=w.read(bookpath) if bookpath.exists() else {}
def new(v):
    a={}
    folder=dest/'videos'/v
    paths=list(folder.glob('*.json'))+list((dest/'windows').glob('*/videos/'+v+'/*.json'))
    times=len(w.read(base/'videos'/v/'full.json')['frame_indices'])//2
    total=17+3*(1+(max(0,times-12)+7)//8)
    if len(paths)!=total:raise SystemExit(f'{v} incomplete ({len(paths)}/{total})')
    for p in paths:
        r=w.read(p)
        assert r['v5_hash']==w.V5 and r['video']==v and r['fold']==refs[v]['fold']
        for obj in w.decoded(r)[1]:
            key=w.key(v,obj)
            if key not in prev and set(obj['labels'])&set(refs[v]['labels']):
                q={k:obj[k] for k in ['desc','detail','labels']}
                assert a.setdefault(key,q)==q
    return dict(sorted(a.items()))
for arg in sys.argv[1:]:
    if arg=='--local':continue
    v,sep,codes=arg.partition('=')
    assert v in MULTI
    items={v:new(v)}
    if sep:
        submit(refs,items,book,{v:codes})
        print('accepted',v,len(items[v]))
    else:
        render(refs,items,[v])
if any('=' in arg for arg in sys.argv[1:]):w.write(bookpath,book)

