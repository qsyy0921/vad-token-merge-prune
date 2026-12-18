"""Real sequence shortening and greedy V5 JSON decoding on held-out, entire videos.
Ground truth and coarse boxes never enter the video picker, processor or prompt."""
from intervene import *
import re, hashlib, gc
PILOT_VIDEOS=['08_0077','08_0080','07_0048','08_0044']
POLICIES=['full','semantic','uniform','random','norm']
def equal_semantics(scores,k):
    """Take one unused candidate from each ranked concept per round. Duplicates pool the budget."""
    n,m=scores.shape
    rank=np.argsort(-scores,axis=0,kind='stable')
    selected=np.zeros(n,dtype=bool)
    ptr=np.zeros(m,dtype=int)
    count=0
    while count<k:
        for j in range(m):
            while ptr[j]<n and selected[rank[ptr[j],j]]:ptr[j]+=1
            if ptr[j]==n:continue
            selected[rank[ptr[j],j]]=True
            count+=1
            if count==k:break
    return selected

def indices(sc,norm,v,k,policy):
    """Preserve at least one token in each temporal group, with equal per-time budgets."""
    m=norm.shape[1]
    rng=np.random.default_rng(seed('v5',v))
    keep=[]
    for s,n in zip(sc,norm):
        if policy=='semantic':flag=equal_semantics(s,k)
        elif policy=='norm':flag=choose(n,k)
        elif policy=='random':flag=choose(rng.random(m),k)
        elif policy=='uniform':flag=uniform(m,k)
        else:raise ValueError(policy)
        assert flag.sum()==k
        keep.append(flag)
    return np.concatenate(keep)
def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()
@torch.no_grad()
def decode(e,context,x,z,keep,limit):
    base=sync_time()
    args=e.decoder_input(context,x,z,keep)
    n=args['inputs_embeds'].size(1)
    next_pos=int(context[1].max())+1
    out=e.m.language_model(**args,use_cache=True)
    cache=out.past_key_values
    token=e.net.lm_head(out.last_hidden_state[:,-1]).argmax(dim=-1,keepdim=True)
    prefill=sync_time()-base
    eos=e.net.generation_config.eos_token_id
    if isinstance(eos,int):eos=[eos]
    seq=[];stop=False
    del out,args
    for i in range(limit):
        a=int(token.item())
        if a in eos:
            stop=True;break
        seq.append(a)
        if len(seq)==limit:break
        # Cache address is compacted; text continuation keeps original unpruned M-RoPE coordinates.
        pid=torch.full((3,1,1),next_pos+i,device=x.device,dtype=torch.long)
        out=e.m.language_model(input_ids=token,position_ids=pid,past_key_values=cache,use_cache=True)
        cache=out.past_key_values
        token=e.net.lm_head(out.last_hidden_state[:,-1]).argmax(dim=-1,keepdim=True)
    seconds=sync_time()-base
    return dict(answer=e.tok.decode(seq,skip_special_tokens=True),n_generated=len(seq),prompt_tokens=n,stop=stop,
                prefill_s=prefill,llm_s=seconds,first_tokens=seq[:10])
@torch.no_grad()
def check_decode(e,d,text):
    # Different input from the calibration and projection data. Only compare execution paths.
    v='01_0014';m=d.meta[v];ns=sample_time(m)[:4]
    g=CFG['primary_grid']
    array=rescale(get_frames(v,ns),g)
    x,z=e.encode(array,g)
    context=e.tokens(text,ns,m['fps'],g,False)
    r=decode(e,context,x,z,None,8)
    md=dict(fps=m['fps'],total_num_frames=m['frames'],frames_indices=list(ns))
    inp=e.proc(text=[e.prompt(text,False)],videos=[array],video_metadata=[md],do_sample_frames=False,do_resize=False,return_tensors='pt').to(e.device)
    assert torch.equal(inp.input_ids,context[0])
    official=e.net.generate(**inp,do_sample=False,max_new_tokens=8,use_cache=True)
    b=official[0,inp.input_ids.shape[1]:].tolist()
    print('GREEDY comparison',r['first_tokens'],b,flush=True)
    assert r['first_tokens']==b
    keep=np.ones(len(x),bool)
    other=decode(e,context,x,z,keep,8)
    assert other['first_tokens']==b
    dump(OUT/'v5_check.json',dict(unpruned=r['first_tokens'],keep100=other['first_tokens'],official=b))
@torch.no_grad()
def video(e,d,v,text,ratio,limit,policies):
    assert v in d.group
    fold=d.group[v]
    g=CFG['primary_grid'];n=g[0]*g[1];k=max(1,round(n*ratio))
    base=OUT/'videos'/v;base.mkdir(parents=True,exist_ok=True)
    def name(pol):return base/(pol+(''if pol=='full'else f'_{k}')+'.json')
    if all(name(p).exists()for p in policies):return
    meta=d.meta[v];ns=sample_time(meta)
    if len(ns)%2:ns.append(ns[-1])
    pairs=len(ns)//2
    t0=sync_time()
    tokens=[];layers=[[],[],[]]
    for start in range(0,len(ns),8):
        arr=rescale(get_frames(v,ns[start:start+8]),g)
        x,z=e.encode(arr,g)
        tokens.append(x)
        for a,t in zip(layers,z):a.append(t)
    x=torch.cat(tokens);z=[torch.cat(a)for a in layers]
    del tokens,layers
    cx=e.tokens(text,ns,meta['fps'],g,False)
    assert x.shape==(pairs*n,4096)
    enc_s=sync_time()-t0
    print('VIDEO',v,pairs,n,len(x),'encode',round(enc_s,2),flush=True)
    proj=Projector(fold,list(d.questions),e.device)
    start=sync_time()
    scores=proj(x).reshape(pairs,n,-1).cpu().numpy()
    proj_s=sync_time()-start
    start=sync_time()
    norm=x.float().norm(dim=1).reshape(pairs,n).cpu().numpy()
    norm_s=sync_time()-start
    for p in policies:
        if name(p).exists():continue
        torch.cuda.reset_peak_memory_stats()
        t=sync_time()
        keep=None if p=='full' else indices(scores,norm,v,k,p)
        sel_s=sync_time()-t+(proj_s if p=='semantic'else norm_s if p=='norm'else 0)
        nr=len(x) if keep is None else int(keep.sum())
        if keep is not None:
            np.save(base/f'{p}_{k}_indices.npy',np.flatnonzero(keep).astype('int32'))
        result=decode(e,cx,x,z,keep,limit)
        obj=None;strict=False
        try:
            obj=json.loads(result['answer'])
            strict=isinstance(obj,dict)and isinstance(obj.get('异常类别'),list)and isinstance(obj.get('异常对象'),list)
        except (ValueError,TypeError):pass
        info=dict(video=v,fold=fold,policy=p,grid=g,frame_indices=ns,frames_fps=meta['fps'],visual_full=len(x),
                  visual_kept=nr,retention=nr/len(x),encoder_s=enc_s,selection_s=sel_s,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  v5_hash=hashlib.sha256(text.encode()).hexdigest(),strict_json=strict,parsed=obj,**result)
        assert result['prompt_tokens']==cx[0].numel()-len(x)+nr
        dump(name(p),info)
        print('V5',v,p,nr,'prefill',round(result['prefill_s'],2),'s','generated',result['n_generated'],
              'elapsed',round(result['llm_s'],2),'valid',strict, 'labels',obj.get('异常类别') if strict else None,flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--videos',nargs='+',default=PILOT_VIDEOS)
    ap.add_argument('--policies',nargs='+',default=POLICIES,choices=POLICIES)
    ap.add_argument('--ratio',type=float,default=.25)
    ap.add_argument('--limit',type=int,default=512)
    args=ap.parse_args()
    assert 0<args.ratio<=1
    e=Engine();d=Campus()
    text=(DS/'prompts/v5.txt').read_bytes().decode('utf8')
    check_decode(e,d,text)
    for v in args.videos:
        video(e,d,v,text,args.ratio,args.limit,args.policies)
        gc.collect();torch.cuda.empty_cache()
    print('VIDEO COMPLETE')
if __name__=='__main__':main()
