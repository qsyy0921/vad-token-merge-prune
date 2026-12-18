"""Original V5, full clips, original M-RoPE and all deep streams. Only equal-length decodes share a batch."""
from pathlib import Path
import sys,os,json,time,gc,hashlib,collections,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'temporal_4090')]
from extract import cohort,frames,encode,Engine,G,DEV
from decode import run_batch,sync_time,torch
from whole_score import V5,decoded,read,table
from campus import dump
R=ROOT/'outputs/running3'
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--suite',choices=['main','pilot','all'],default='all')
    ap.add_argument('--batch',type=int,default=7)
    args=ap.parse_args()
    folds,mm=cohort()
    info=read(R/'selection.json');assert info['videos']==100 and info['legacy_equal']
    text=(ROOT/'data/v5.txt').read_text('utf8')
    assert hashlib.sha256(text.encode()).hexdigest()==V5
    e=Engine();assert e.device_info['deepstack']==[8,16,24]
    k=202
    cache={};buckets=collections.defaultdict(list)
    for v in sorted(folds):
        if args.suite=='pilot' and v not in DEV:continue
        ns=frames(mm[v]);fps=mm[v]['fps']
        ctx=e.tokens(text,ns,fps,G,False)
        length=ctx[0].numel()-(405-k)*(len(ns)//2)
        cache[v]=ctx,ns,fps
        buckets[length].append(v)
    # Include the seven fixed development videos as a mechanism ablation. Never select by model answer.
    groups=[]
    if args.suite!='pilot':
        for n,vs in sorted(buckets.items(),key=lambda item:(not any(v in DEV for v in item[1]),-len(item[1]),item[0])):
            b=max(1,min(args.batch,66000//n))
            for i in range(0,len(vs),b):groups.append([(v,'event')for v in vs[i:i+b]])
    if args.suite!='main':
        for v in DEV:
            groups.append([(v,m) for m in ('static','track','eventflat','motion','semantic')])
    def target(v,m):return R/f'videos/{v}/{m}_{k}.json'
    def mask(v,b,m,ex):
        with np.load(R/f'plans/{v}.npz')as a:
            assert a['ns'].tolist()==ex[-1]['frame_indices']
            return np.unpackbits(a[f'{m}_{b}'],axis=1,count=405,bitorder='little').astype(bool).ravel()
    def execute(work):
        examples={}
        for v in dict.fromkeys(v for v,_ in work):
            ctx,ns,fps=cache[v];start=sync_time()
            x,z=encode(e,v,mm[v])
            assert len(z)==3 and all(u.shape==x.shape for u in z)
            meta=dict(video=v,fold=folds[v],grid=list(G),frame_indices=ns,frames_fps=fps,visual_full=len(x),
                      encoder_s=sync_time()-start,v5_hash=V5)
            examples[v]=(ctx,x,z,None,None,0.,0.,meta)
        run_batch(e,examples,k,work,selector=mask,dest=R)
    checks=[]
    start=time.time()
    for i,work in enumerate(groups,1):
        gc.collect();torch.cuda.empty_cache()
        pending=[(v,m)for v,m in work if not target(v,m).exists()]
        print('START',i,len(groups),work,flush=True)
        if pending:
            failed=False
            try:execute(pending)
            except torch.cuda.OutOfMemoryError:failed=True
            if failed:
                gc.collect();torch.cuda.empty_cache()
                for item in pending:execute([item])
        for v,m in work:
            path=target(v,m);o=read(path);idx=np.load(path.with_name(path.stem+'_indices.npy'))
            with np.load(R/f'plans/{v}.npz')as p:
                assert np.array_equal(idx,np.flatnonzero(np.unpackbits(p[f'{m}_{k}'],axis=1,count=405,bitorder='little')))
            old=read(ROOT/f'outputs/main/whole/videos/{v}/semantic_202.json')
            assert o['v5_hash']==old['v5_hash']==V5 and o['frame_indices']==old['frame_indices']
            assert o['visual_kept']==old['visual_kept']==k*len(o['frame_indices'])//2
            assert o['prompt_tokens']==old['prompt_tokens']
            checks.append(dict(video=v,method=m,valid=int(decoded(o)[2]),schema=int(decoded(o)[3]),stop=int(o['stop']),
                     n=len(idx),prompt=o['prompt_tokens'],prior_identical=int(o['answer']==old['answer'])if m=='semantic'else ''))
        table(R/f'infer_{args.suite}.csv',checks)
        print('DONE',len(checks),'elapsed',round(time.time()-start,1),flush=True)
    assert len(checks)==sum(map(len,groups))
    print('COMPLETE',len(checks),flush=True)
if __name__=='__main__':main()
