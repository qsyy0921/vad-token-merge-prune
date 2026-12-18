"""Generate all 107 videos. No reference labels or actor/event regions are used to rank PMVs."""
from video import *
from transformers.cache_utils import DynamicCache
from collections import defaultdict
import shutil

DEST = OUT / 'whole'
RATES = (101, 202)
COMPRESSED = ('semantic', 'uniform', 'random', 'norm')
LIMIT = 512

def cohort(d):
    """Preserve every original holdout. Supplemental clips are never scored."""
    group = dict(d.group)
    by_scene = {v[:2]:f for v,f in group.items()}
    assert all(by_scene[v[:2]] == f for v,f in group.items())
    for v in d.meta:
        # Scene 09 has no calibration examples in any fold. Use B as the fixed fallback.
        group.setdefault(v, by_scene.get(v[:2], 'B'))
    assert len(group)==107
    return group

def pairs(d,v):
    ns=sample_time(d.meta[v])
    if len(ns)%2: ns.append(ns[-1])
    return ns

def filepath(v,pol,k):
    return DEST/'videos'/v/(pol+('' if pol=='full' else f'_{k}')+'.json')

@torch.no_grad()
def prepare(e,d,folds,v,text):
    g=CFG['primary_grid']
    ns=pairs(d,v)
    n=g[0]*g[1]
    start=sync_time()
    chunks=[e.encode(rescale(get_frames(v,ns[a:a+8]),g),g) for a in range(0,len(ns),8)]
    x=torch.cat([t[0] for t in chunks])
    z=[torch.cat([t[1][i] for t in chunks]) for i in range(3)]
    del chunks
    ctx=e.tokens(text,ns,d.meta[v]['fps'],g,False)
    assert n==405 and x.shape==(len(ns)//2*n,4096)
    enc=sync_time()-start
    proj=Projector(folds[v],list(d.questions),e.device)
    start=sync_time()
    sc=proj(x).reshape(-1,n,12).cpu().numpy()
    ps=sync_time()-start
    start=sync_time()
    norm=x.float().norm(dim=1).reshape(-1,n).cpu().numpy()
    ns_time=sync_time()-start
    assert np.isfinite(sc).all() and np.isfinite(norm).all()
    meta=dict(video=v,fold=folds[v],grid=g,frame_indices=ns,frames_fps=d.meta[v]['fps'],
              visual_full=len(x),encoder_s=enc,v5_hash=hashlib.sha256(text.encode()).hexdigest())
    return ctx,x,z,sc,norm,ps,ns_time,meta

class BatchCache(DynamicCache):
    """Only equal lengths, no padding. Never concatenate a previous sample along time."""
    def __init__(self,config,count,prompt,limit):
        super().__init__(config=config)
        self.capacity=prompt+limit
        self.batch=count
        self.prompt=prompt
        self.pos=prompt

    def import_row(self,row,src):
        assert len(self.layers)==len(src.layers) and src.get_seq_length()==self.prompt
        for layer,other in zip(self.layers,src.layers):
            for name in ('keys','values'):
                a=getattr(other,name)
                assert a.shape[0]==1 and a.shape[2]==self.prompt
                if row==0:
                    setattr(layer,name,a.new_empty((self.batch,a.shape[1],self.capacity,a.shape[3])))
                getattr(layer,name)[row:row+1,:,:self.prompt,:].copy_(a)
            layer.is_initialized=True

    def get_seq_length(self,layer_idx=0):
        return self.pos

    def get_mask_sizes(self,cache_position,layer_idx=0):
        return self.pos+cache_position.numel(),0

    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        assert key_states.shape[2]==1 and self.pos<self.capacity
        layer=self.layers[layer_idx]
        n=self.pos+1
        for a,b in ((layer.keys,key_states),(layer.values,value_states)):
            a[:,:,self.pos:n,:].copy_(b)
        return layer.keys[:,:,:n,:],layer.values[:,:,:n,:]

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
        assert keep.dtype==bool and len(keep)==len(x) and np.all(keep.reshape(-1,405).sum(1)==k)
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
def compare(e,d,folds,text):
    # Compare complete answer strings, selected positions and token prefixes on four pilot cases.
    audit=[]
    for v in PILOT_VIDEOS:
        for k in RATES:
            for pol in COMPRESSED:
                name=filepath(v,pol,k)
                old=OUT/'videos'/v/name.name
                a,b=read(old),read(name)
                assert a['frame_indices']==b['frame_indices'] and a['prompt_tokens']==b['prompt_tokens']
                assert a['v5_hash']==b['v5_hash'] and a['visual_kept']==b['visual_kept']
                ids=lambda f:np.load(f.with_name(f.stem+'_indices.npy'))
                assert np.array_equal(ids(old),ids(name))
                audit.append(dict(video=v,k=k,policy=pol,same_indices=True,same_prefix=a['first_tokens']==b['first_tokens'],
                    same_answer=a['answer']==b['answer'],same_classes=(a['parsed'] or {}).get('异常类别')==(b['parsed'] or {}).get('异常类别')))
    dump(DEST/'pilot_parity.json',audit)
    print('PILOT PARITY',len(audit),{k:sum(x[k] for x in audit) for k in audit[0] if k.startswith('same')},flush=True)
    assert all(a['same_prefix'] for a in audit)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--max-videos',type=int,default=4)
    ap.add_argument('--kv-budget',type=int,default=108000)
    ap.add_argument('--pilot-only',action='store_true')
    args=ap.parse_args()
    assert args.max_videos>0
    d=Campus()
    folds=cohort(d)
    text=(DS/'prompts/v5.txt').read_bytes().decode('utf8')
    e=Engine()
    check_decode(e,d,text)
    if not args.pilot_only:
        # Complete missing baseline rows using the same serial routine. Copy only validated results.
        for v in sorted(folds):
            if not (OUT/'videos'/v/'full.json').exists():
                d.group[v]=folds[v]
                video(e,d,v,text,.25,LIMIT,['full'])
            old=OUT/'videos'/v/'full.json'
            r=read(old)
            assert r['frame_indices']==pairs(d,v) and r['visual_full']==r['visual_kept']
            assert r['fold']==folds[v] and r['v5_hash']==hashlib.sha256(text.encode()).hexdigest()
            f=filepath(v,'full',0)
            f.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(old,f)
    jobs=[[v] for v in PILOT_VIDEOS]
    if not args.pilot_only:
        same=defaultdict(list)
        for v in sorted(set(folds)-set(PILOT_VIDEOS)):
            same[len(pairs(d,v))//2].append(v)
        # Process a reproducible mix of scenes and clip lengths. No use of GT, output or scores.
        bylen=[]
        for n,rows in sorted(same.items()):
            cap=max(1,min(args.max_videos,args.kv_budget//(4*(n*(max(RATES)+12)+1600))))
            for i in range(0,len(rows),cap):bylen.append(rows[i:i+cap])
        jobs+=sorted(bylen,key=lambda vs:seed('fullrun',vs))
    for group in jobs:
        tasks={k:[(v,p) for v in group for p in COMPRESSED if not filepath(v,p,k).exists()] for k in RATES}
        if not any(tasks.values()):continue
        gc.collect();torch.cuda.empty_cache()
        ex={v:prepare(e,d,folds,v,text) for v in group}
        for k,work in tasks.items():
            if not work:continue
            equal=defaultdict(list)
            for v,p in work:
                ctx,x,*_=ex[v]
                equal[ctx[0].numel()-len(x)+len(x)//405*k].append((v,p))
            for items in equal.values():
                try:run_batch(e,ex,k,items)
                except torch.cuda.OutOfMemoryError:
                    print('GPU memory fallback',items,flush=True)
                else:continue
                gc.collect();torch.cuda.empty_cache()
                for a in range(0,len(items),4):run_batch(e,ex,k,items[a:a+4])
        del ex
        if group==[PILOT_VIDEOS[-1]]:compare(e,d,folds,text)
    compare(e,d,folds,text)
    if not args.pilot_only:
        assert sum(len(list((DEST/'videos'/v).glob('*.json'))) for v in folds)==963
        (DEST/'prompt_v5.txt').write_bytes(text.encode('utf8'))
        eligible={r['id'] for r in d.folds['membership'] if r['usable']}
        ns={v:sample_time(m) for v,m in d.meta.items()}
        dump(DEST/'sampling.json',dict(videos=len(ns),frames=sum(len(s) for s in ns.values()),
             scored_frames=sum(len(ns[v]) for v in eligible),scored_padded=sum(len(ns[v])%2 for v in eligible),
             first_last=all(s[0]==0 and s[-1]==d.meta[v]['frames']-1 for v,s in ns.items()),
             stats=[dict(video=v,source_frames=d.meta[v]['frames'],source_fps=d.meta[v]['fps'],
                         sampled=len(s),padded=len(s)%2) for v,s in ns.items()]))
    print('WHOLE COMPLETE',flush=True)

if __name__=='__main__':main()
