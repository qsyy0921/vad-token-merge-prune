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

from fullrun import BatchCache,sync_time,LIMIT,filepath,indices,torch
from engine import Engine
from extract import encode
from whole_score import V5,decoded
from policy import METHODS
import policy
import gc,hashlib
# Same decoder as fullrun.run_batch, with its fixed-per-pair budget assertion
# replaced by an exact whole-sequence budget and bounds on every time group.
@torch.no_grad()
def run_batch(e,examples,k,work,limit=LIMIT,*,selector=None,dest=None):
    def target(v,p):
        if dest is None:return filepath(v,p,k)
        return dest/'videos'/v/f'{p}_{k}.json'
    start=sync_time()
    torch.cuda.reset_peak_memory_stats()
    # Single-request prefill preserves each visual scatter, DeepStack and rotary coordinate.
    tokens=[];offsets=[];info=[]
    batchid='_'.join([str(k)]+list(dict.fromkeys(v for v,_ in work)))
    for b,(v,pol) in enumerate(work):
        ctx,x,z,sc,norm,ps,ns_time,meta=examples[v]
        t=sync_time()
        keep=indices(sc,norm,v,k,pol) if selector is None else selector(v,k,pol,examples[v])
        assert keep.dtype==bool and len(keep)==len(x) and int(keep.sum())==(len(x)//405)*k
        assert np.all((keep.reshape(-1,405).sum(1)>0)&(keep.reshape(-1,405).sum(1)<=405))
        sel=sync_time()-t+(ps if pol=='semantic' else ns_time if pol=='norm' else 0.)
        f=target(v,pol)
        f.parent.mkdir(exist_ok=True,parents=True)
        np.save(f.with_name(f.stem+'_indices.npy'),np.flatnonzero(keep).astype('int32'))
        t=sync_time()
        args=e.decoder_input(ctx,x,z,keep)
        n=args['inputs_embeds'].size(1)
        offsets.append(int(ctx[1].max())+1)
        out=e.m.language_model(**args,use_cache=True)
        tokens.append(e.net.lm_head(out.last_hidden_state[:,-1]).argmax(-1,keepdim=True))
        prefill=sync_time()-t
        if b==0:
            cache=BatchCache(e.m.language_model.config,len(work),n,limit)
        assert n==cache.prompt==ctx[0].numel()-len(x)+int(keep.sum())
        cache.import_row(b,out.past_key_values)
        del out,args
        info.append(dict(**meta,policy=pol,visual_kept=int(keep.sum()),retention=float(keep.mean()),
                         selection_s=sel,prefill_s=prefill,prompt_tokens=n,batch_id=batchid,batch_size=len(work)))
    eos=e.net.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    seq=[[] for _ in work]
    done=[False for _ in work]
    token=torch.cat(tokens,dim=0)
    orig=torch.tensor(offsets,device=e.device)[None,:,None].expand(3,-1,-1)
    dec=sync_time()
    for i in range(limit):
        for row,a in enumerate(token.flatten().tolist()):
            if done[row]:continue
            if a in eos:done[row]=True
            else:seq[row].append(a)
        if all(done) or i+1==limit:break
        # Rows are independent. Completed rows produce no further saved outputs.
        out=e.m.language_model(input_ids=token,position_ids=orig+i,past_key_values=cache,use_cache=True)
        cache.pos+=1
        token=e.net.lm_head(out.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
        del out
    end=sync_time()
    for i,(v,pol) in enumerate(work):
        answer=e.tok.decode(seq[i],skip_special_tokens=True)
        try:obj=json.loads(answer)
        except (TypeError,ValueError):obj=None
        strict=isinstance(obj,dict) and isinstance(obj.get('异常类别'),list) and isinstance(obj.get('异常对象'),list)
        r=dict(**info[i],answer=answer,n_generated=len(seq[i]),first_tokens=seq[i][:10],stop=done[i],
               batch_wall_s=end-start,batch_decode_s=end-dec,peak_gib=torch.cuda.max_memory_allocated()/2**30,
               strict_json=strict,parsed=obj)
        dump(target(v,pol),r)
    print('BATCH',batchid,len(work),'prefill',round(sum(x['prefill_s'] for x in info),2),
          'wall',round(end-start,2),'peak',round(r['peak_gib'],2),'lengths',[len(s) for s in seq],flush=True)


@torch.no_grad()
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch",type=int,default=8)
    args=parser.parse_args()
    assert 1<=args.batch<=8
    d,mm=cohort()
    text=(ROOT/'data/v5.txt').read_text('utf8')
    assert hashlib.sha256(text.encode()).hexdigest()==V5
    assert text==(DS/'prompts/v5.txt').read_bytes().decode()
    e=Engine()
    assert list(e.device_info['deepstack'])==[8,16,24]
    checks=[]
    for v in DEV:
        gc.collect();torch.cuda.empty_cache()
        ns=frames(mm[v])
        with np.load(OUT/'plans'/f'{v}.npz') as p:
            assert ns==p['ns'].tolist() and str(p['fold'])==d[v]
            masks={(name,k):np.unpackbits(p[name+'_'+str(k)],axis=1,count=405,bitorder='little').astype(bool)
                   for k in policy.K for name in METHODS}
        start=sync_time()
        x,z=encode(e,v,mm[v])
        assert x.shape==(len(ns)//2*405,4096) and len(z)==3 and all(q.shape==x.shape for q in z)
        ctx=e.tokens(text,ns,mm[v]['fps'],G,False)
        meta=dict(video=v,fold=d[v],grid=list(G),frame_indices=ns,frames_fps=mm[v]['fps'],visual_full=len(x),
                  encoder_s=sync_time()-start,v5_hash=V5)
        ex=(ctx,x,z,None,None,0.,0.,meta)
        def pick(video,b,n,ex):
            assert video==v
            return masks[n,b].ravel()
        for k in policy.K:
            # The old equal-length, same-device control must select exactly the same indices.
            ref=ROOT/f'outputs/binding/videos/{v}/native_{k}.json'
            old=read(ref)
            assert np.array_equal(np.flatnonzero(masks['base',k]),np.load(ref.with_name(ref.stem+'_indices.npy')))
            assert old['frame_indices']==ns and old['v5_hash']==V5
            print('START',v,k,len(ns)//2,flush=True)
            for start0 in range(0,len(METHODS),args.batch):
                names=METHODS[start0:start0+args.batch]
                if not all((OUT/'videos'/v/f'{m}_{k}.json').is_file()for m in names):
                    run_batch(e,{v:ex},k,[(v,m)for m in names],selector=pick,dest=OUT)
            for m in METHODS:
                p=OUT/'videos'/v/f'{m}_{k}.json';r=read(p)
                idx=np.load(p.with_name(p.stem+'_indices.npy'))
                assert np.array_equal(idx,np.flatnonzero(masks[m,k]))
                assert old['prompt_tokens']==r['prompt_tokens']==ctx[0].numel()-len(x)+len(idx)
                assert len(idx)==r['visual_kept']==k*(len(ns)//2)
                assert r['frame_indices']==ns and r['v5_hash']==V5 and r['fold']==d[v]
                if m=='base':print('PARITY',v,k,int(r['answer']==old['answer']),flush=True)
                checks.append(dict(video=v,method=m,budget=k,prompt=r['prompt_tokens'],visual=len(idx),
                    valid=int(decoded(r)[2]),schema=int(decoded(r)[3]),stop=int(r['stop']),previous_same=int(r['answer']==old['answer']) if m=='base'else ''))
            table(OUT/'checks.csv',checks)
        print('DONE',v,len(checks),flush=True)
        del x,z,ex,ctx
    assert len(checks)==112
    dump(OUT/'runs.json',dict(methods=METHODS,budgets=policy.K,videos=DEV,runs=len(checks),valid=sum(q['valid']for q in checks),
        control_same=sum(int(q['previous_same'])for q in checks if q['method']=='base')))
if __name__=='__main__':main()

