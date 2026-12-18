from pathlib import Path
import os,sys,hashlib,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from campus import CFG,DS,read,jl,get_frames,rescale,sample_time,dump,table
import numpy as np
OUT=ROOT/'outputs/temporal_4090'
G=(27,15)
DEV=('01_0026','03_0033','04_0046','05_0017','05_0023','07_0006','07_0049')
def cohort():
    folds={r['id']:r['held_out_fold'] for r in read(ROOT/'data/folds.json')['membership'] if r['usable']}
    meta={r['id']:r for r in jl(DS/'video_manifest.jsonl') if r['split']=='testing'}
    assert len(folds)==100 and len(meta)==107
    return folds,meta
def frames(m):
    ns=sample_time(m)
    return ns+ns[-1:]*(len(ns)%2)

from hybrid import combine
from policy import K,CUES,METHODS,select
def run():
    import gc
    fold,meta=cohort()
    save=OUT/'plans';save.mkdir(exist_ok=True)
    order=list(DEV)+sorted(set(fold)-set(DEV))
    stamp={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name("policy.py"),ROOT/"src/hybrid.py"]}
    dump(OUT/'selection_spec.json',dict(methods=METHODS,cues=CUES,budgets=K,grid=G,dev=DEV,source=stamp,allocation='within-clip rank +/-45%, symmetric rounding',cap=.25,epochs=0))
    for i,v in enumerate(order,1):
        src=OUT/'maps'/f'{v}.npz'
        until=time.time()+420
        while not src.exists():
            if time.time()>until:raise TimeoutError(v)
            time.sleep(1)
        path=save/f'{v}.npz'
        with np.load(src)as raw: maps=dict(raw)
        assert maps['ns'].tolist()==frames(meta[v]) and str(maps['fold'])==fold[v]
        masks,trace=select(maps,combine)
        assert len(masks)==16
        temp=path.with_suffix('.tmp.npz')
        packed={f'{name}_{k}':np.packbits(z,axis=1,bitorder='little') for (name,k),z in masks.items()}
        np.savez_compressed(temp,**packed,**trace,ns=maps['ns'],fold=fold[v])
        temp.replace(path)
        if i<=7 or i%10==0:print('PLAN',i,v,len(trace['strength']),trace['edges'],flush=True)
    print('PLANS READY',len(order),flush=True)
if __name__=='__main__':run()

