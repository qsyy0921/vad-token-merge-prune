"""End-to-end study on a single device. Preserve historical mix75 selections for all sparsely edited masks,
record a recomputed mix75 control, and decode an uncompressed control on the same 4090.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bind_gpu import *

def frozen(v,meta,raw,k):
    import json
    p=ROOT/'outputs/next/3_hybrid/videos'/v/f'mix75_{k}.json'
    q=read(p)
    assert q['v5_hash']==V5 and q['grid']==list(G) and q['frame_indices']==meta['frame_indices'] and q['fold']==meta['fold']
    idxfile=p.with_name(p.stem+'_indices.npy')
    idx=np.load(idxfile,allow_pickle=False)
    assert np.all(np.diff(idx)>0) and idx[0]>=0 and idx[-1]<raw.size
    assert q['visual_kept']==len(idx)==len(raw)*k
    mask=np.zeros_like(raw)
    mask.ravel()[idx]=True
    assert (mask.sum(1)==k).all()
    return mask
@torch.no_grad()
def run_whole(e,d,segment=True):
    panel=regions()['multi']
    text=(D/'v5.txt').read_text('utf8')
    assert hashlib.sha256(text.encode()).hexdigest()==V5
    audits=[];checks=[];pairs=[];blocks=[]
    policies=['replay',*RULES,'native']
    for v in MULTI:
        gc.collect();torch.cuda.empty_cache()
        ex=prepare(e,d,d.group,v,text)
        ctx,x,z,sc,norm,ps,nt,meta=ex
        current={k:np.stack([combine(s,n,k,.75)for s,n in zip(sc,norm)])for k in K}
        origin={k:frozen(v,meta,current[k],k)for k in K}
        print('ENCODED',v,len(sc),{k:int((current[k]&~origin[k]).sum()) for k in K},flush=True)
        def source(t):
            q=slice(t*405,(t+1)*405)
            return four(x[q],[a[q]for a in z]),sc[t],norm[t]
        masks,audit=template_run(v,panel[v],source,origin)
        masks['full',405]=np.ones_like(origin[K[0]])
        for k in K:
            masks['replay',k]=origin[k]
            masks['native',k]=current[k]
            for method in RULES:
                for g in set(range(len(sc)))-panel[v].keys():
                    assert np.array_equal(masks[method,k][g],origin[k][g])
        audits.extend(audit)
        for k in K:
            for p,q in [('native','replay'),('frame','replay'),('oracle_pmv','frame'),('oracle_joint','oracle_pmv'),
                        ('shuffle_joint','oracle_joint'),('link_joint','link_pmv'),('link_joint','oracle_joint')]:
                shifts=(masks[p,k]&~masks[q,k]).sum(1)
                pairs.append(dict(video=v,budget=k,method=p,reference=q,changed_slots=shifts.sum(),
                       changed_groups=(shifts>0).sum(),annotated_groups=len(panel[v]),groups=len(shifts)))
        def launch(fx,k,dest,methods,i,j):
            def picker(vid,b,pol,example):
                assert vid==v and b==k
                return masks[pol,b][i:j].reshape(-1)
            existing=[(dest/'videos'/v/f'{m}_{k}.json').exists() for m in methods]
            # Batched decode for equal prompt lengths, independent prefills. Redo an interrupted microbatch.
            if not all(existing):
                print('RUN',v,k,dest.name,len(methods),flush=True)
                run_batch(e,{v:fx},k,[(v,m) for m in methods],selector=picker,dest=dest)
            for m in methods:
                p=dest/'videos'/v/f'{m}_{k}.json'
                r=read(p);idx=np.load(p.with_name(p.stem+'_indices.npy'))
                assert np.array_equal(idx,np.flatnonzero(masks[m,k][i:j]))
                assert len(idx)==k*(j-i)==r['visual_kept']
                assert r['grid']==list(G) and r['v5_hash']==V5 and r['fold']==d.group[v]
                assert r['frame_indices']==meta['frame_indices'][2*i:2*j]
                assert r['prompt_tokens']==fx[0][0].numel()-(j-i)*(405-k)
                checks.append(dict(video=v,method=m,budget=k,start=i,end=j,scope=dest.name,
                    valid=int(decoded(r)[2]),schema=int(decoded(r)[3]),kept=len(idx)))
        for k in K:launch(ex,k,STORE,policies,0,len(sc))
        launch(ex,405,STORE,['full'],0,len(sc))
        if segment:
            for i,j in clips(len(sc)):
                name=f'w{i:03d}_{j:03d}'
                ns=meta['frame_indices'][i*2:j*2]
                mm=dict(meta,frame_indices=ns,visual_full=405*(j-i),source_group_offset=i)
                fc=e.tokens(text,ns,d.meta[v]['fps'],G,False)
                chunk=slice(i*405,j*405)
                xx=(fc,x[chunk],[t[chunk]for t in z],sc[i:j],norm[i:j],ps,nt,mm)
                launch(xx,202,STORE/'windows'/name,['replay','oracle_joint','link_joint'],i,j)
                blocks.append(dict(video=v,name=name,first=ns[0],last=ns[-1],start=i,end=j))
                del xx
        del ex,x,z,ctx
        table(STORE/'mask_change.csv',pairs);table(STORE/'tracks.csv',audits)
        table(STORE/'runs.csv',checks);table(STORE/'windows.csv',blocks)
        print('VIDEO DONE',v,len(checks),flush=True)
    assert sum(r['scope']==STORE.name for r in checks)==len(MULTI)*(len(K)*len(policies)+1)
    dump(STORE/'runs.json',dict(scope='sparse oracle regions with distractors',videos=MULTI,policies=policies,
                 extra_controls=['native_101','native_202','full_405'],whole_runs=len(checks)-3*len(blocks),windows=len(blocks),runs=len(checks),
                 valid=sum(r['valid']for r in checks),windowed=segment,order=LAYER_NAMES))
if __name__=='__main__':
    d=Campus();e=Engine()
    validate_data(d,e)
    run_whole(e,d,True)
    print('WHOLE 4090 OK',flush=True)

