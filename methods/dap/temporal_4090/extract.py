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

import torch
from engine import Engine
from project import Projector
from functools import lru_cache
from torch.nn.functional import normalize
@lru_cache(None)
def layer(h):
    ids=[r['id']for r in read(ROOT/'data/concepts.json')]
    a=Projector(h,ids,'cuda')
    src=ROOT/f'outputs/next/4_expand/fold_{h}.npz'
    p=np.load(src)
    w=torch.as_tensor(p['W'],device='cuda')
    u=torch.as_tensor(p['U'],device='cuda')
    assert w.shape==u.shape==(62,4096)
    assert torch.equal(a.W,w[[list(p['ids']).index(n) for n in ids]])
    return a,w,(w*u).sum(1),p['ids'],hashlib.sha256(src.read_bytes()).hexdigest()
@torch.no_grad()
def encode(e,video,m):
    ns=frames(m)
    chunks=[e.encode(rescale(get_frames(video,ns[i:i+8]),G),G) for i in range(0,len(ns),8)]
    return torch.cat([x for x,_ in chunks]),[torch.cat([z[j]for _,z in chunks]) for j in range(3)]
@torch.no_grad()
def descriptors(x,z,fold):
    proj,w,b,ids,digest=layer(fold)
    a=x.float();T=len(a)//405
    scores=(a@w.T-b).reshape(T,405,62)
    s12=proj(x).reshape(T,405,12)
    scales=a.norm(dim=-1).reshape(T,405)
    assert all(torch.isfinite(v).all() for v in [s12,scores,scales])
    # Distances at fixed spatial positions. Absolute motion is not inferred from the DaP directions.
    moves=[]
    for stream in [x,*z]:
        q=normalize(stream.float().reshape(T,405,-1),dim=-1)
        step=(1-(q[1:]*q[:-1]).sum(-1)).clamp(0,2)
        both=torch.zeros((T,405),device=x.device)
        both[1:]=step;both[:-1]=torch.maximum(both[:-1],step)
        moves.append(both)
        del q
    # Adjacent post-merger appearance correspondence, with per-pair background centering.
    q=a.reshape(T,405,-1)
    q=normalize(q-q.mean(1,keepdim=True),dim=-1)
    y,x0=torch.meshgrid(torch.arange(15,device=x.device),torch.arange(27,device=x.device),indexing='ij')
    dy,dx=torch.meshgrid(torch.arange(-2,3,device=x.device),torch.arange(-2,3,device=x.device),indexing='ij')
    y=y.reshape(-1,1)+dy.reshape(1,-1);x0=x0.reshape(-1,1)+dx.reshape(1,-1)
    good=(x0>=0)&(x0<27)&(y>=0)&(y<15)
    allowed=torch.zeros(405,405,dtype=torch.bool,device=x.device)
    allowed[torch.arange(405,device=x.device)[:,None].expand_as(y)[good],(y*27+x0)[good]]=True
    sim=torch.bmm(q[:-1],q[1:].transpose(1,2)).masked_fill(~allowed[None],-2.)
    def neighbors(s):
        val,ix=s.topk(2,dim=-1)
        return ix[:,:,0].cpu().numpy().astype('int16'),val.cpu().numpy().astype('float32')
    front,fw=neighbors(sim);back,bw=neighbors(sim.transpose(1,2))
    return dict(s=scores.cpu().numpy(),base=s12.cpu().numpy(),norm=scales.cpu().numpy(),
        change=torch.stack(moves).cpu().numpy(),front=front,fw=fw,back=back,bw=bw,ids=ids,fold=fold,sha=digest)
def run():
    import gc
    e=Engine(); fold,meta=cohort()
    assert e.device_info['deepstack']==[8,16,24]
    OUT.mkdir(exist_ok=True);(OUT/'maps').mkdir(exist_ok=True)
    dump(OUT/'environment.json',e.device_info)
    ordered=list(DEV)+sorted(set(fold)-set(DEV))
    t0=time.time(); n=0
    for i,v in enumerate(ordered,1):
        path=OUT/'maps'/(v+'.npz')
        if path.exists():
            with np.load(path)as r:assert r['ns'].tolist()==frames(meta[v]) and str(r['fold'])==fold[v]
            continue
        x,z=encode(e,v,meta[v]);r=descriptors(x,z,fold[v])
        temp=path.with_suffix('.tmp.npz')
        np.savez(temp,ns=frames(meta[v]),**r)
        temp.replace(path);n+=len(x)//405
        del x,z,r
        if i%5==0 or i<=7:print('MAP',i,v,n,round(time.time()-t0,2),flush=True)
    print('MAPS OK',len(ordered))
if __name__=='__main__':run()

