"""Repeat two primary conditions in the extra batch of six controls. Match prompt, device, precision and batch size."""
from decode import *
from supplement import EX,NAMES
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
        with np.load(EX/'plans'/f'{v}.npz') as p:
            assert ns==p['ns'].tolist() and str(p['fold'])==d[v]
            masks={(name,k):np.unpackbits(p[name+'_'+str(k)],axis=1,count=405,bitorder='little').astype(bool)
                   for k in policy.K for name in NAMES}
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
            for start0 in range(0,len(NAMES),args.batch):
                names=NAMES[start0:start0+args.batch]
                if not all((EX/'videos'/v/f'{m}_{k}.json').is_file()for m in names):
                    run_batch(e,{v:ex},k,[(v,m)for m in names],selector=pick,dest=EX)
            for m in NAMES:
                p=EX/'videos'/v/f'{m}_{k}.json';r=read(p)
                idx=np.load(p.with_name(p.stem+'_indices.npy'))
                assert np.array_equal(idx,np.flatnonzero(masks[m,k]))
                assert old['prompt_tokens']==r['prompt_tokens']==ctx[0].numel()-len(x)+len(idx)
                assert len(idx)==r['visual_kept']==k*(len(ns)//2)
                assert r['frame_indices']==ns and r['v5_hash']==V5 and r['fold']==d[v]
                if m in ['base','joint']:
                    check=ROOT/f'outputs/temporal_4090/videos/{v}/{m}_{k}.json'
                    assert np.array_equal(idx,np.load(check.with_name(check.stem+'_indices.npy')))
                    print('PARITY',v,k,m,int(r['answer']==read(check)['answer']),flush=True)
                checks.append(dict(video=v,method=m,budget=k,prompt=r['prompt_tokens'],visual=len(idx),
                    valid=int(decoded(r)[2]),schema=int(decoded(r)[3]),stop=int(r['stop']),previous_same=int(r['answer']==old['answer']) if m=='base'else ''))
            table(EX/'checks.csv',checks)
        print('DONE',v,len(checks),flush=True)
        del x,z,ex,ctx
    assert len(checks)==112
    dump(EX/'runs.json',dict(methods=NAMES,budgets=policy.K,videos=DEV,runs=len(checks),valid=sum(q['valid']for q in checks),
        control_same=sum(int(q['previous_same'])for q in checks if q['method']=='base')))
if __name__=='__main__':main()

