"""Whole-video V5 runs for follow-up studies. Each stage can be resumed separately."""
from replace import *
from fullrun import prepare,run_batch,pairs
import whole_score as ws
C=EX/'3_hybrid'
D62=EX/'4_expand'
JOBS={2:(B,['outside']),3:(C,['mix75','mix50','mix25','near']),4:(D62,['extend'])}

def selector(v,k,pol,example):
    if pol=='outside':return replace_video(v,k).reshape(-1)
    if pol=='extend':
        from extend import select62
        return select62(v,k,example)
    from hybrid import mixed
    return mixed(v,k,pol,example)
def audit(dest,policies,videos):
    records=[]
    for v in videos:
        ref=read(BASE/'videos'/v/'full.json')
        for k in K:
            for p in policies:
                name=dest/'videos'/v/(p+f'_{k}.json')
                r=read(name)
                assert r['frame_indices']==ref['frame_indices'] and r['v5_hash']==ws.V5 and r['fold']==ref['fold']
                assert r['prompt_tokens']==ref['prompt_tokens']-ref['visual_full']+r['visual_kept']
                idx=np.load(name.with_name(name.stem+'_indices.npy'))
                assert idx[0]>=0 and idx[-1]<ref['visual_full'] and np.all(np.diff(idx)>0)
                assert len(idx)==r['visual_kept']==ref['visual_full']//405*k
                assert np.all(np.bincount(idx//405)==k)
                if p=='outside':assert np.array_equal(idx,np.flatnonzero(replace_video(v,k)))
                if p in ('mix75','mix50','mix25'):
                    mm=np.zeros(r['visual_full'],bool);mm[idx]=True
                    a,b,c,f=partition(v,k);mm=mm.reshape(a.shape)
                    assert np.all(mm[a]) and not mm[f].any()
                    nb=np.rint(b.sum(1)*int(p[-2:])/100).astype(int)
                    assert np.array_equal((mm&b).sum(1),nb)
                records.append(dict(video=v,fold=r['fold'],method=p,k=k,valid=int(ws.decoded(r)[2]),
                                    full=r['visual_full'],kept=r['visual_kept'],eos=int(r['stop']),prompt=r['prompt_tokens']))
    table(dest/'checks.csv',records)
    dump(dest/'checks.json',dict(videos=len(videos),runs=len(records),valid=sum(r['valid']for r in records),
                                 policies=policies,grid=G,seed=CFG['seed'],indices_checked=len(records)))
def start(step):
    dest,policies=JOBS[step]
    if step==2:assert (B/'qa.csv').exists()
    if step==3:assert (B/'checks.json').exists()
    if step==4:assert (D62/'matrix.json').exists()
    d=Campus()
    text=(DS/'prompts/v5.txt').read_bytes().decode('utf8')
    assert hashlib.sha256(text.encode()).hexdigest()==ws.V5
    same=defaultdict(list)
    for v in sorted(d.group):same[len(pairs(d,v))//2].append(v)
    plan=[]
    for n,vs in sorted(same.items()):
        limit=max(1,min(7,108000//(len(policies)*(n*214+1600))))
        plan.extend(vs[i:i+limit] for i in range(0,len(vs),limit))
    plan.sort(key=lambda vs:seed('study',vs))
    print('PLAN',step,len(plan),sum(map(len,plan)),policies,flush=True)
    e=Engine()
    for ii,vs in enumerate(plan):
        todo={k:[(v,p)for v in vs for p in policies if not (dest/'videos'/v/f'{p}_{k}.json').exists()]for k in K}
        if not any(todo.values()):continue
        gc.collect();torch.cuda.empty_cache()
        ex={v:prepare(e,d,d.group,v,text) for v in vs}
        for k,work in todo.items():
            equal=defaultdict(list)
            for v,p in work:
                ctx,x,*_=ex[v]
                equal[ctx[0].numel()-len(x)+len(x)//405*k].append((v,p))
            for items in equal.values():
                try:run_batch(e,ex,k,items,selector=selector,dest=dest)
                except torch.cuda.OutOfMemoryError:print('split batch after OOM',len(items),flush=True)
                else:continue
                gc.collect();torch.cuda.empty_cache()
                for j in range(0,len(items),2):run_batch(e,ex,k,items[j:j+2],selector=selector,dest=dest)
        del ex
        print('GROUP',ii+1,len(plan),vs,flush=True)
    audit(dest,policies,sorted(d.group))
    print('STUDY DONE',step,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('step',type=int,choices=JOBS)
    start(ap.parse_args().step)
