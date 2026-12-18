"""Post-hoc repeat of five observed running-category or strict-attribution changes.
Use a within-video, same-device batch for both policies. Keep separate from the 100-clip study.
"""
from infer import *
CLIPS=['01_0138','04_0001','05_0022','08_0080','08_0179']
@torch.no_grad()
def verify():
    folds,mm=cohort();e=Engine()
    text=(ROOT/'data/v5.txt').read_text('utf8')
    assert hashlib.sha256(text.encode()).hexdigest()==V5
    workdir=R/'repeat'
    rows=[]
    for v in CLIPS:
        ns=frames(mm[v]);fps=mm[v]['fps']
        ctx=e.tokens(text,ns,fps,G,False)
        start=sync_time();x,z=encode(e,v,mm[v])
        meta=dict(video=v,fold=folds[v],grid=list(G),frame_indices=ns,frames_fps=fps,visual_full=len(x),encoder_s=sync_time()-start,v5_hash=V5)
        ex=(ctx,x,z,None,None,0.,0.,meta)
        with np.load(R/f'plans/{v}.npz')as a:
            masks={m:np.unpackbits(a[m+'_202'],axis=1,count=405,bitorder='little').ravel().astype(bool)for m in ['semantic','event']}
            assert a['ns'].tolist()==ns
        def take(vid,b,m,example):return masks[m]
        run_batch(e,{v:ex},202,[(v,m)for m in masks],selector=take,dest=workdir)
        for m,old in [('semantic',ROOT/'outputs/main/whole'),('event',R)]:
            path=f'videos/{v}/{m}_202.json'
            before=read(old/path);after=read(workdir/path)
            assert after['prompt_tokens']==before['prompt_tokens']
            assert np.array_equal(np.load(workdir/f'videos/{v}/{m}_202_indices.npy'),np.load(old/f'videos/{v}/{m}_202_indices.npy'))
            prior,now=decoded(before),decoded(after)
            item=dict(video=v,method=m,same_answer=int(before['answer']==after['answer']),valid=int(now[2]),
                      previous_running=int('running'in prior[0]),running=int('running' in now[0]),same_object_evidence=int(
                       [(z['desc'],z['labels'],z['detail'])for z in now[1]]==[(z['desc'],z['labels'],z['detail'])for z in prior[1]]))
            rows.append(item);print(item,flush=True)
        del x,z,ctx,ex
        table(workdir/'audit.csv',rows)
if __name__=='__main__':verify()
