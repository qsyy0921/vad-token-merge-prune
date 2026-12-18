"""Frozen, model-internal study. Use an existing Qwen3-VL deployment with baseline artifacts."""
from bind_select import *
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from campus import Campus,DS,OUT,sample_time,crop,rescale,get_frames,overlap
from fullrun import prepare,run_batch,DEST
from engine import Engine
from fit import load_vectors
from ablate import ASK,batch_margin
from whole_score import V5,decoded
from hybrid import combine
import torch,gc,argparse
G=(27,15)
K=(101,202)
PROBED=['R01','R05','R06']
def validate_data(d,e):
    assert tuple(CFG['primary_grid'])==G and len(d.group)==100
    assert list(e.device_info['deepstack'])==[8,16,24]
    assert hashlib.sha256((D/'v5.txt').read_bytes()).hexdigest()==V5
    assert (D/'v5.txt').read_bytes()==(DS/'prompts/v5.txt').read_bytes()
    for name,sha in read(D/'binding_sha.json').items():
        assert hashlib.sha256((DS/'testing'/'frames'/name).read_bytes()).hexdigest()==sha
    for g in regions().values():
        for v,ts in g.items():
            frames=sample_time(d.meta[v])
            for t,rs in ts.items():
                assert all(r['frames']==frames[2*t:2*t+2]for r in rs)
def four(x,z):
    assert len(z)==3 and all(x.shape==q.shape for q in z)
    return torch.stack([x,*z]).float().cpu().numpy()
@torch.no_grad()
def identify(d,e):
    groups=regions();scores=[];jobs=defaultdict(list);feat={}
    for panel,gg in groups.items():
        for v,ts in gg.items():
            if sum(len(rs)>=2 for rs in ts.values())<2:continue
            for t,rs in ts.items():
                if len(rs)>=2:jobs[v,tuple(rs[0]['frames'])].extend(rs)
    for (v,ns),rr in sorted(jobs.items()):
        x,z=e.encode(rescale(get_frames(v,ns),G),G)
        arr=four(x,z)
        for r in rr:feat[r['id']]=descriptor(arr,r['boxes'])
    for panel,gg in groups.items():
        for v,ts in gg.items():scores.extend(retrieval(panel,v,ts,feat,MODES))
    assert len(scores)==(252+24)*7
    for q in aggregate_id(scores,STORE):
        if q['scope']=='all':print('IDENTITY',q['panel'],q['method'],q['top1'],flush=True)
    dump(STORE/'identity_check.json',dict(pairs=len(jobs),rows=len(scores),stream_order=LAYER_NAMES,grid=G))
def grad4(e,context,x,z,mask):
    # One independent shared offset on each stream, differentiated together at zero.
    w=torch.as_tensor(mask,dtype=torch.float32,device=x.device)[:,None]
    assert w.sum()>0
    delta=torch.zeros(4,x.shape[-1],device=x.device,requires_grad=True)
    inputs=[(q.float()+w*delta[j]).to(q.dtype)for j,q in enumerate([x,*z])]
    m=e.margin(context,inputs[0],inputs[1:])
    grad,=torch.autograd.grad(m,delta)
    assert torch.isfinite(grad).all()and (grad.norm(dim=-1)>0).all()
    return grad.detach().cpu().numpy()
def relation_fit(e,d):
    grid=CFG['crop_grid'];cs=PROBED
    for h in 'ABC':
        w0,_=load_vectors(h,cs)
        fitted=[];checks=[]
        for j,c in enumerate(cs):
            rows=d.calibration(c,h,CFG['shots'])
            by=defaultdict(list)
            for i,r in enumerate(rows):
                v,ns=r['video'],r['frames']
                assert d.group[v]!=h
                im,b,sz=crop(get_frames(v,ns),r['boxes'],r['cues'])
                x,z=e.encode(rescale(im,grid),grid)
                context=e.tokens(d.questions[c],ns,d.meta[v]['fps'],grid)
                mask=overlap(b,grid,size=sz,mode='any')
                with torch.enable_grad():g=grad4(e,context,x,z,mask)
                by[v].append(g)
                if i==0:
                    with torch.enable_grad():old=e.gradient(context,x,z,mask)[0]
                    assert float(normalized(old)@normalized(g[0]))>.999
            mat=np.mean([np.mean(g,axis=0)for g in by.values()],axis=0)
            repeat=float(normalized(w0[j])@normalized(mat[0]))
            assert repeat>.99,(c,repeat)
            checks.append(dict(concept=c,source_videos=sorted(by),reference_cos=repeat,examples=len(rows)))
            mat[0]=w0[j]
            fitted.append(mat)
        np.savez_compressed(STORE/f'relation_{h}.npz',W=np.stack(fitted),concepts=cs,streams=LAYER_NAMES)
        dump(STORE/f'relation_{h}.json',checks)
        print('CALIBRATION',h,flush=True)
def disjoint(w,r):
    # Compare equal counts of regions unique to target and control; never replace a shared cell twice.
    a=np.flatnonzero((w>0)&(r==0));b=np.flatnonzero((r>0)&(w==0))
    k=min(len(a),len(b),6)
    if not k:return None
    return (a[np.argsort(-w[a],kind='stable')[:k]],b[np.argsort(-r[b],kind='stable')[:k]])
def edited(original,which,where):
    q=list(original)
    for j in which:
        vals=q[j]
        a=vals.clone()
        a[torch.as_tensor(where,device=a.device)]=vals.float().mean(0).to(vals.dtype)
        q[j]=a
    return q[0],q[1:],None
@torch.no_grad()
def test_relation(e,d):
    obs=[];causes=[]
    dirs={h:np.load(STORE/f'relation_{h}.npz')['W'] for h in 'ABC'}
    for b in d.bind:
        h=b['fold'];u=b['equipment_source_id'];neg=b['person_id']
        assert d.key(u)==d.key(neg)
        v,ns=d.key(u);assert h==d.group[v]
        x,z=e.encode(rescale(get_frames(v,ns),G),G)
        arr=four(x,z)
        for c in b['pair_labels']:
            part='P06'if c=='R06'else'O01'
            if not all((k,p)in d.screen and d.screen[k,p]['label']=='1' for k,p in [(u,c),(u,part),(neg,part)]):continue
            true,other=[weights(d.boxes(k,part))for k in [u,neg]]
            vector=dirs[h][PROBED.index(c)]
            raw=np.einsum('lnd,ld->ln',arr,vector)
            standardized=(raw-raw.mean(1,keepdims=True))/np.maximum(1e-8,raw.std(1,keepdims=True))
            flags=disjoint(true,other)
            for name,ix in MODES.items():
                s=standardized[ix].mean(0)
                delta=float(s@(true-other))
                obs.append(dict(concept=c,method=name,video=v,fold=h,id=b['id'],difference=delta,
                  win=float(delta>0)+.5*float(delta==0),target=u,control=neg))
            if flags is None:continue
            ctx=e.tokens(ASK[c],ns,d.meta[v]['fps'],G)
            for name,ix in MODES.items():
                variants=[(x,z,None)]+[edited([x,*z],ix,g)for g in flags]
                m=batch_margin(e,ctx,variants)
                causes.append(dict(concept=c,method=name,video=v,fold=h,id=b['id'],n=len(flags[0]),
                    reference=m[0],target_drop=m[0]-m[1],control_drop=m[0]-m[2],delta=m[2]-m[1]))
    table(STORE/'binding_scores.csv',obs);table(STORE/'binding_interventions.csv',causes)
    report=[]
    for c in PROBED:
        for m in MODES:
            a=[q for q in obs if q['method']==m and q['concept']==c]
            b=[q for q in causes if q['method']==m and q['concept']==c]
            p=by_video(a,'win');eff=by_video(b,'delta')
            drop,lo,hi=ci(eff.values())
            report.append(dict(concept=c,method=m,comparisons=len(a),videos=len(p),win=np.mean(list(p.values()))if p else '',
                intervention_pairs=len(b),intervention_videos=len(eff),drop_difference=drop,low=lo,high=hi))
    table(STORE/'binding_summary.csv',report)
    print('BINDING',len(obs),len(causes),flush=True)

def baseline(v,s,n,k):
    m=np.stack([combine(raw,norm,k,.75)for raw,norm in zip(s,n)])
    old=ROOT/'outputs/next/3_hybrid/videos'/v/f'mix75_{k}_indices.npy'
    if old.is_file():assert np.array_equal(np.flatnonzero(m),np.load(old))
    return m
def clips(t,length=12,stride=8):
    starts=list(range(0,max(0,t-length+1),stride))
    if not starts or starts[-1]!=max(0,t-length):starts.append(max(0,t-length))
    return [(i,min(i+length,t))for i in starts]
@torch.no_grad()
def run_whole(e,d,segment=True):
    panel=regions()['multi']
    text=(D/'v5.txt').read_text('utf8')
    assert hashlib.sha256(text.encode()).hexdigest()==V5
    audits=[];checks=[];pairs=[];blocks=[]
    policies=['replay',*RULES]
    for v in MULTI:
        gc.collect();torch.cuda.empty_cache()
        ex=prepare(e,d,d.group,v,text)
        ctx,x,z,sc,norm,ps,nt,meta=ex
        origin={k:baseline(v,sc,norm,k)for k in K}
        def source(t):
            q=slice(t*405,(t+1)*405)
            return four(x[q],[a[q]for a in z]),sc[t],norm[t]
        masks,audit=template_run(v,panel[v],source,origin)
        for k in K:masks['replay',k]=origin[k]
        audits.extend(audit)
        for k in K:
            for p,q in [('frame','replay'),('oracle_pmv','frame'),('oracle_joint','oracle_pmv'),
                        ('shuffle_joint','oracle_joint'),('link_joint','link_pmv'),('link_joint','oracle_joint')]:
                shifts=(masks[p,k]&~masks[q,k]).sum(1)
                pairs.append(dict(video=v,budget=k,method=p,reference=q,changed_slots=shifts.sum(),
                       changed_groups=(shifts>0).sum(),annotated_groups=len(panel[v]),groups=len(shifts)))
        def launch(fx,k,dest,methods,i,j):
            def picker(vid,b,pol,example):
                assert vid==v and b==k
                return masks[pol,b][i:j].reshape(-1)
            for l in range(0,len(methods),2):
                items=[(v,m) for m in methods[l:l+2]if not (dest/'videos'/v/f'{m}_{k}.json').exists()]
                if items:run_batch(e,{v:fx},k,items,selector=picker,dest=dest)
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
    assert sum(r['scope']==STORE.name for r in checks)==len(MULTI)*len(K)*len(policies)
    dump(STORE/'runs.json',dict(scope='sparse oracle regions with distractors',videos=MULTI,policies=policies,
                 whole_runs=len(checks)-3*len(blocks),windows=len(blocks),runs=len(checks),
                 valid=sum(r['valid']for r in checks),windowed=segment,order=LAYER_NAMES))
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task',choices=['all','identity','relations','whole'],default='all')
    ap.add_argument('--no-windows',action='store_true')
    args=ap.parse_args()
    STORE.mkdir(exist_ok=True,parents=True)
    d=Campus();e=Engine()
    validate_data(d,e)
    dump(STORE/'environment.json',e.device_info)
    if args.task in ('all','identity'):identify(d,e)
    if args.task in ('all','relations'):
        relation_fit(e,d)
        test_relation(e,d)
    if args.task in ('all','whole'):run_whole(e,d,not args.no_windows)
    print('BINDING DONE',args.task,flush=True)
if __name__=='__main__':run()
